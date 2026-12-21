//! Persistent stdio server supporting JSON Lines and length-prefixed MessagePack,
//! with file-path, inline binary, and OS Shared Memory I/O.

use std::collections::HashMap;
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use image::GenericImageView;
use pixelator_core::gpu::GpuContext;
use pixelator_core::sampling::SampleMode;
use pixelator_core::{pixelate_rgba, PixelateConfig, PixelateOutput};
use serde::{Deserialize, Serialize};
use serde_bytes::ByteBuf;

#[cfg(not(windows))]
use shared_memory::{Shmem, ShmemConf};

#[cfg(windows)]
mod win_shm {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr;

    type HANDLE = *mut core::ffi::c_void;
    const INVALID_HANDLE_VALUE: HANDLE = -1isize as HANDLE;
    const PAGE_READWRITE: u32 = 0x04;
    const FILE_MAP_ALL_ACCESS: u32 = 0xF001F;
    const FILE_MAP_READ: u32 = 0x0004;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(
            hfile: HANDLE,
            attrs: *const core::ffi::c_void,
            flprotect: u32,
            max_size_high: u32,
            max_size_low: u32,
            lpname: *const u16,
        ) -> HANDLE;
        fn OpenFileMappingW(
            desired_access: u32,
            inherit_handle: i32,
            lpname: *const u16,
        ) -> HANDLE;
        fn MapViewOfFile(
            hmapping: HANDLE,
            desired_access: u32,
            offset_high: u32,
            offset_low: u32,
            num_bytes: usize,
        ) -> *mut u8;
        fn UnmapViewOfFile(base_addr: *const u8) -> i32;
        fn CloseHandle(h: HANDLE) -> i32;
    }

    fn to_wide(s: &str) -> Vec<u16> {
        OsStr::new(s).encode_wide().chain(Some(0)).collect()
    }

    pub struct WinShmem {
        handle: HANDLE,
        ptr: *mut u8,
        len: usize,
    }

    impl WinShmem {
        pub fn open_read(name: &str, len: usize) -> Result<Self, String> {
            let wide = to_wide(name);
            let handle = unsafe { OpenFileMappingW(FILE_MAP_READ, 0, wide.as_ptr()) };
            if handle.is_null() {
                return Err(format!(
                    "OpenFileMappingW({name:?}) failed: {}",
                    std::io::Error::last_os_error()
                ));
            }
            let ptr = unsafe { MapViewOfFile(handle, FILE_MAP_READ, 0, 0, len) };
            if ptr.is_null() {
                let err = std::io::Error::last_os_error();
                unsafe { CloseHandle(handle) };
                return Err(format!("MapViewOfFile({name:?}) failed: {err}"));
            }
            Ok(Self { handle, ptr, len })
        }

        pub fn create(name: &str, len: usize) -> Result<Self, String> {
            let wide = to_wide(name);
            let size = len.max(1) as u64;
            let hi = (size >> 32) as u32;
            let lo = (size & 0xFFFF_FFFF) as u32;
            let handle = unsafe {
                CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    ptr::null(),
                    PAGE_READWRITE,
                    hi,
                    lo,
                    wide.as_ptr(),
                )
            };
            if handle.is_null() {
                return Err(format!(
                    "CreateFileMappingW({name:?}) failed: {}",
                    std::io::Error::last_os_error()
                ));
            }
            let ptr = unsafe { MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, len.max(1)) };
            if ptr.is_null() {
                let err = std::io::Error::last_os_error();
                unsafe { CloseHandle(handle) };
                return Err(format!("MapViewOfFile({name:?}) failed: {err}"));
            }
            Ok(Self { handle, ptr, len })
        }

        pub fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }

        pub fn as_slice_mut(&mut self) -> &mut [u8] {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    impl Drop for WinShmem {
        fn drop(&mut self) {
            unsafe {
                if !self.ptr.is_null() {
                    UnmapViewOfFile(self.ptr);
                }
                if !self.handle.is_null() {
                    CloseHandle(self.handle);
                }
            }
        }
    }
}

#[cfg(windows)]
type OwnedShm = win_shm::WinShmem;
#[cfg(not(windows))]
type OwnedShm = Shmem;

use crate::{has_alpha_channel, save_output};

static SHM_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServerProtocol {
    Json,
    Msgpack,
}

#[derive(Deserialize)]
struct ShmInputSpec {
    name: String,
    in_width: usize,
    in_height: usize,
    #[serde(default)]
    has_alpha: bool,
}

#[derive(Serialize)]
struct ShmOutputSpec {
    name: String,
    size: usize,
}

#[derive(Deserialize)]
struct ServerRequest {
    #[serde(default)]
    cmd: Option<String>,
    /// For `cmd: "release_shm"`
    #[serde(default)]
    name: Option<String>,

    // Input options (one of: input path, shm_input, or inline input_rgba)
    #[serde(default)]
    input: Option<PathBuf>,
    #[serde(default)]
    shm_input: Option<ShmInputSpec>,
    #[serde(default)]
    input_rgba: Option<ByteBuf>,
    #[serde(default)]
    in_width: Option<usize>,
    #[serde(default)]
    in_height: Option<usize>,
    #[serde(default)]
    has_alpha: bool,

    // Output options (file path, shm_output=true, or return_rgba=true)
    #[serde(default)]
    output: Option<PathBuf>,
    #[serde(default)]
    shm_output: bool,
    #[serde(default)]
    return_rgba: bool,

    // Pixelation parameters
    #[serde(default)]
    width: Option<usize>,
    #[serde(default)]
    height: Option<usize>,
    #[serde(default = "default_colors")]
    colors: usize,
    #[serde(default = "default_scale")]
    scale: usize,
    #[serde(default = "default_iters")]
    iters: usize,
    #[serde(default = "default_strength")]
    strength: f64,
    #[serde(default = "default_exaggeration")]
    exaggeration: f64,
    #[serde(default = "default_true")]
    smooth: bool,
    #[serde(default = "default_smoothness")]
    smoothness: f64,
    #[serde(default = "default_true")]
    denoise: bool,
    #[serde(default = "default_denoise_radius")]
    denoise_radius: usize,
    #[serde(default)]
    repeat_x: bool,
    #[serde(default)]
    repeat_y: bool,
    #[serde(default = "default_sample_mode")]
    sample_mode: String,
    #[serde(default = "default_max_k")]
    max_k: usize,
    #[serde(default = "default_chroma_restore")]
    chroma_restore: f32,
    #[serde(default = "default_alpha_threshold")]
    alpha_threshold: f32,
    #[serde(default = "default_seed")]
    seed: u64,
}

fn default_colors() -> usize { 16 }
fn default_scale() -> usize { 1 }
fn default_iters() -> usize { 40 }
fn default_strength() -> f64 { 0.35 }
fn default_exaggeration() -> f64 { 1.0 }
fn default_true() -> bool { true }
fn default_smoothness() -> f64 { 0.15 }
fn default_denoise_radius() -> usize { 1 }
fn default_sample_mode() -> String { "kmeans".to_string() }
fn default_max_k() -> usize { 6 }
fn default_chroma_restore() -> f32 { 1.0 }
fn default_alpha_threshold() -> f32 { 0.5 }
fn default_seed() -> u64 { 42 }

#[derive(Serialize, Default)]
struct ServerResponse {
    status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    protocol: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gpu: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pong: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    released: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    width: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    height: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    has_alpha: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    elapsed_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    shm_output: Option<ShmOutputSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rgba: Option<ByteBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    palette_rgb: Option<ByteBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    indices: Option<ByteBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    message: Option<String>,
}

fn error_response(msg: impl Into<String>) -> ServerResponse {
    ServerResponse {
        status: "error",
        message: Some(msg.into()),
        ..Default::default()
    }
}

fn write_response(
    out: &mut impl Write,
    protocol: ServerProtocol,
    resp: &ServerResponse,
) -> io::Result<()> {
    match protocol {
        ServerProtocol::Json => {
            serde_json::to_writer(&mut *out, resp)?;
            out.write_all(b"\n")?;
            out.flush()
        }
        ServerProtocol::Msgpack => {
            let bytes = rmp_serde::to_vec_named(resp)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let len = (bytes.len() as u32).to_le_bytes();
            out.write_all(&len)?;
            out.write_all(&bytes)?;
            out.flush()
        }
    }
}

fn read_request_msgpack(stdin: &mut impl Read) -> io::Result<Option<Result<ServerRequest, String>>> {
    let mut len_buf = [0u8; 4];
    match stdin.read_exact(&mut len_buf) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let len = u32::from_le_bytes(len_buf) as usize;
    let mut payload = vec![0u8; len];
    stdin.read_exact(&mut payload)?;
    match rmp_serde::from_slice::<ServerRequest>(&payload) {
        Ok(req) => Ok(Some(Ok(req))),
        Err(e) => Ok(Some(Err(format!("Invalid MessagePack request: {e}")))),
    }
}

fn scale_rgba_nn(rgba: &[u8], w: usize, h: usize, scale: usize) -> Vec<u8> {
    if scale <= 1 {
        return rgba.to_vec();
    }
    let sw = w * scale;
    let sh = h * scale;
    let mut out = Vec::with_capacity(sw * sh * 4);
    for y in 0..sh {
        let sy = y / scale;
        for x in 0..sw {
            let off = (sy * w + (x / scale)) * 4;
            out.extend_from_slice(&rgba[off..off + 4]);
        }
    }
    out
}

enum InputBuffer {
    Owned(Vec<u8>),
    Shm { shmem: OwnedShm, len: usize },
}

impl InputBuffer {
    fn as_slice(&self) -> &[u8] {
        match self {
            InputBuffer::Owned(v) => v.as_slice(),
            InputBuffer::Shm { shmem, len } => {
                #[cfg(windows)]
                {
                    &shmem.as_slice()[..*len]
                }
                #[cfg(not(windows))]
                {
                    unsafe { &shmem.as_slice()[..*len] }
                }
            }
        }
    }
}

fn load_input(
    req: &ServerRequest,
) -> Result<(InputBuffer, usize, usize, bool), Box<dyn std::error::Error>> {
    if let Some(ref shm_spec) = req.shm_input {
        let expected = shm_spec.in_width * shm_spec.in_height * 4;
        #[cfg(windows)]
        let shmem = win_shm::WinShmem::open_read(&shm_spec.name, expected)?;
        #[cfg(not(windows))]
        let shmem = {
            let s = ShmemConf::new()
                .os_id(&shm_spec.name)
                .open()
                .map_err(|e| format!("Failed to open input shm {:?}: {e}", shm_spec.name))?;
            if s.len() < expected {
                return Err(format!(
                    "Input shm {:?} too small: {} < {}",
                    shm_spec.name,
                    s.len(),
                    expected
                )
                .into());
            }
            s
        };
        // Zero-copy: pass mapped slice directly into pixelator-core; dropped before response
        return Ok((
            InputBuffer::Shm { shmem, len: expected },
            shm_spec.in_width,
            shm_spec.in_height,
            shm_spec.has_alpha,
        ));
    }

    if let Some(ref bytes) = req.input_rgba {
        let w = req.in_width.ok_or("input_rgba requires 'in_width'")?;
        let h = req.in_height.ok_or("input_rgba requires 'in_height'")?;
        let expected = w * h * 4;
        if bytes.len() != expected {
            return Err(format!("input_rgba size mismatch: {} != {}", bytes.len(), expected).into());
        }
        return Ok((InputBuffer::Owned(bytes.to_vec()), w, h, req.has_alpha));
    }

    if let Some(ref path) = req.input {
        let img = image::open(path)?;
        let (w, h) = img.dimensions();
        let has_alpha = has_alpha_channel(&img);
        return Ok((
            InputBuffer::Owned(img.to_rgba8().into_raw()),
            w as usize,
            h as usize,
            has_alpha,
        ));
    }

    Err("Request must specify one of 'input', 'shm_input', or 'input_rgba'".into())
}

fn allocate_output_shm(
    owned_shm: &mut HashMap<String, OwnedShm>,
    data: &[u8],
) -> Result<ShmOutputSpec, Box<dyn std::error::Error>> {
    let pid = std::process::id();
    let seq = SHM_COUNTER.fetch_add(1, Ordering::Relaxed);
    let name = format!("pixelator_out_{pid}_{seq}");
    #[cfg(windows)]
    let shmem = {
        let mut s = win_shm::WinShmem::create(&name, data.len())?;
        s.as_slice_mut()[..data.len()].copy_from_slice(data);
        s
    };
    #[cfg(not(windows))]
    let shmem = {
        let mut s = ShmemConf::new()
            .size(data.len().max(1))
            .os_id(&name)
            .create()
            .map_err(|e| format!("Failed to create output shm {name:?}: {e}"))?;
        unsafe {
            s.as_slice_mut()[..data.len()].copy_from_slice(data);
        }
        s
    };
    owned_shm.insert(name.clone(), shmem);
    Ok(ShmOutputSpec {
        name,
        size: data.len(),
    })
}

fn handle_request(
    req: ServerRequest,
    gpu: Option<&GpuContext>,
    owned_shm: &mut HashMap<String, OwnedShm>,
) -> (ServerResponse, bool) {
    if let Some(cmd) = req.cmd.as_deref() {
        return match cmd {
            "ping" => (
                ServerResponse {
                    status: "ok",
                    pong: Some(true),
                    ..Default::default()
                },
                false,
            ),
            "release_shm" => {
                let Some(name) = req.name else {
                    return (error_response("release_shm requires 'name'"), false);
                };
                if owned_shm.remove(&name).is_some() {
                    (
                        ServerResponse {
                            status: "ok",
                            released: Some(name),
                            ..Default::default()
                        },
                        false,
                    )
                } else {
                    (
                        error_response(format!("Unknown or already released shm: {name:?}")),
                        false,
                    )
                }
            }
            "quit" | "exit" => (
                ServerResponse {
                    status: "bye",
                    ..Default::default()
                },
                true,
            ),
            other => (error_response(format!("Unknown cmd: {other:?}")), false),
        };
    }

    if req.output.is_none() && !req.shm_output && !req.return_rgba {
        return (
            error_response("Specify at least one of 'output', 'shm_output: true', or 'return_rgba: true'"),
            false,
        );
    }
    if req.scale < 1 {
        return (error_response("scale must be >= 1"), false);
    }

    let t0 = Instant::now();
    let (src_rgba, src_w, src_h, has_alpha) = match load_input(&req) {
        Ok(v) => v,
        Err(e) => return (error_response(e.to_string()), false),
    };

    let (out_w, out_h) = match (req.width, req.height) {
        (None, None) => return (error_response("Specify at least one of width or height"), false),
        (Some(w), None) => (
            w,
            ((src_h as f64) * (w as f64 / src_w as f64)).round().max(1.0) as usize,
        ),
        (None, Some(h)) => (
            ((src_w as f64) * (h as f64 / src_h as f64)).round().max(1.0) as usize,
            h,
        ),
        (Some(w), Some(h)) => (w, h),
    };

    let cfg = PixelateConfig {
        out_width: out_w,
        out_height: out_h,
        palette_size: req.colors,
        max_iters: req.iters,
        strength: req.strength,
        exaggeration: req.exaggeration,
        smooth: req.smooth,
        smoothness: req.smoothness,
        denoise: req.denoise,
        denoise_radius: req.denoise_radius,
        sample_mode: match req.sample_mode.as_str() {
            "nearest" => SampleMode::Nearest,
            _ => SampleMode::KMeans,
        },
        repeat_x: req.repeat_x,
        repeat_y: req.repeat_y,
        max_k: req.max_k,
        chroma_restore: req.chroma_restore,
        chroma_percentile: 75.0,
        alpha_threshold: req.alpha_threshold,
        seed: req.seed,
    };

    let out: PixelateOutput = if let Some(ctx) = gpu {
        match pollster::block_on(ctx.pixelate_rgba(
            src_rgba.as_slice(),
            src_w,
            src_h,
            has_alpha,
            &cfg,
        )) {
            Ok(o) => o,
            Err(e) => return (error_response(e), false),
        }
    } else {
        pixelate_rgba(src_rgba.as_slice(), src_w, src_h, has_alpha, &cfg)
    };
    drop(src_rgba);

    let mut resp = ServerResponse {
        status: "ok",
        width: Some(out.width * req.scale),
        height: Some(out.height * req.scale),
        has_alpha: Some(out.has_alpha),
        ..Default::default()
    };

    if let Some(ref path) = req.output {
        if let Err(e) = save_output(Path::new(path), &out, req.scale) {
            return (error_response(e.to_string()), false);
        }
        resp.output = Some(path.display().to_string());
    }

    if req.shm_output || req.return_rgba {
        let scaled = scale_rgba_nn(&out.rgba, out.width, out.height, req.scale);
        if req.shm_output {
            match allocate_output_shm(owned_shm, &scaled) {
                Ok(spec) => resp.shm_output = Some(spec),
                Err(e) => return (error_response(e.to_string()), false),
            }
        }
        if req.return_rgba {
            resp.rgba = Some(ByteBuf::from(scaled));
            if let Some(pal) = out.palette {
                let mut flat = Vec::with_capacity(pal.len() * 3);
                for c in pal {
                    flat.extend_from_slice(&c);
                }
                resp.palette_rgb = Some(ByteBuf::from(flat));
            }
            if let Some(idx) = out.indices {
                resp.indices = Some(ByteBuf::from(idx));
            }
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    resp.elapsed_ms = Some((elapsed_ms * 10.0).round() / 10.0);
    (resp, false)
}

pub fn run_server(
    use_gpu: bool,
    protocol: ServerProtocol,
) -> Result<(), Box<dyn std::error::Error>> {
    let gpu = if use_gpu {
        Some(pollster::block_on(GpuContext::new())?)
    } else {
        None
    };

    let mut owned_shm: HashMap<String, OwnedShm> = HashMap::new();
    let mut stdout = io::stdout().lock();

    write_response(
        &mut stdout,
        protocol,
        &ServerResponse {
            status: "ready",
            protocol: Some(match protocol {
                ServerProtocol::Json => "json",
                ServerProtocol::Msgpack => "msgpack",
            }),
            gpu: Some(gpu.is_some()),
            ..Default::default()
        },
    )?;

    match protocol {
        ServerProtocol::Json => {
            let stdin = io::stdin();
            for line in stdin.lock().lines() {
                let line = line?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let req = match serde_json::from_str::<ServerRequest>(trimmed) {
                    Ok(r) => r,
                    Err(e) => {
                        write_response(&mut stdout, protocol, &error_response(format!("Invalid JSON: {e}")))?;
                        continue;
                    }
                };
                let (resp, should_exit) = handle_request(req, gpu.as_ref(), &mut owned_shm);
                write_response(&mut stdout, protocol, &resp)?;
                if should_exit {
                    break;
                }
            }
        }
        ServerProtocol::Msgpack => {
            let mut stdin = io::stdin().lock();
            while let Some(parsed) = read_request_msgpack(&mut stdin)? {
                let req = match parsed {
                    Ok(r) => r,
                    Err(msg) => {
                        write_response(&mut stdout, protocol, &error_response(msg))?;
                        continue;
                    }
                };
                let (resp, should_exit) = handle_request(req, gpu.as_ref(), &mut owned_shm);
                write_response(&mut stdout, protocol, &resp)?;
                if should_exit {
                    break;
                }
            }
        }
    }

    // All remaining owned_shm handles are automatically dropped here on exit
    drop(owned_shm);
    Ok(())
}
