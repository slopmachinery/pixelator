use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use clap::{Parser, ValueEnum};
use pixelator_core::sampling::SampleMode;
use pixelator_core::video::{pixelate_video_frames, PaletteMode, VideoConfig, VideoOutput};
use pixelator_core::PixelateConfig;

#[derive(Clone, Copy, ValueEnum)]
enum CliSampleMode {
    Kmeans,
    Nearest,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliPaletteMode {
    Shared,
    PerFrame,
}

#[derive(Parser)]
#[command(
    name = "pixelator-video-rs",
    about = "Information-adaptive video pixel art converter (Rust native CLI: GIF, APNG, MP4)"
)]
struct Args {
    /// Input video path
    input: PathBuf,

    /// Output width in pixels (auto-calculated from --height if omitted)
    #[arg(short = 'W', long)]
    width: Option<usize>,

    /// Output height in pixels (auto-calculated from --width if omitted)
    #[arg(short = 'H', long)]
    height: Option<usize>,

    /// Target pixel-art framerate
    #[arg(long, default_value_t = 10.0)]
    fps: f64,

    /// Palette size (0 to disable palette quantization for APNG/MP4)
    #[arg(short = 'K', long, default_value_t = 16)]
    colors: usize,

    /// Palette calculation mode: shared (global) or per-frame
    #[arg(long, value_enum, default_value_t = CliPaletteMode::Shared)]
    palette_mode: CliPaletteMode,

    /// Output path (.gif, .png/.apng, or .mp4)
    #[arg(short = 'o', long)]
    output: PathBuf,

    /// Spatial nearest-neighbor scale factor
    #[arg(short = 's', long, default_value_t = 1)]
    scale: usize,

    /// Temporal nearest-neighbor upscale factor for MP4 output
    #[arg(long, default_value_t = 1)]
    time_scale: usize,

    /// Max iterations for 2D sampling grid relaxation
    #[arg(long, default_value_t = 30)]
    iters: usize,

    /// Repulsion strength for grid relaxation
    #[arg(long, default_value_t = 0.35)]
    strength: f64,

    /// Global object-scale exaggeration (1.0 = default, >1.0 more extreme, 0.0 = uniform)
    #[arg(short = 'e', long, default_value_t = 1.0)]
    exaggeration: f64,

    /// Disable spatial and temporal grid smoothing (default: on)
    #[arg(long)]
    no_smooth: bool,

    /// Grid Laplacian smoothing weight
    #[arg(long, default_value_t = 0.15)]
    smoothness: f64,

    /// Disable box-blur smoothing before computing information map (default: on)
    #[arg(long)]
    no_denoise: bool,

    /// Box-blur radius for information map denoising
    #[arg(long, default_value_t = 1)]
    denoise_radius: usize,

    /// Wrap horizontally (periodic along X)
    #[arg(long)]
    repeat_x: bool,

    /// Wrap vertically (periodic along Y)
    #[arg(long)]
    repeat_y: bool,

    /// Wrap temporally (seamless time loop for temporal grid smoothing)
    #[arg(long)]
    repeat_t: bool,

    /// Color sampling strategy per cell
    #[arg(long, value_enum, default_value_t = CliSampleMode::Kmeans)]
    sample_mode: CliSampleMode,

    /// Max local clusters per cell in kmeans mode
    #[arg(long, default_value_t = 6)]
    max_k: usize,

    /// Restore OKLch palette chroma toward pre-quantization pixels (0.0 = off)
    #[arg(long, default_value_t = 1.0)]
    chroma_restore: f32,

    /// Max spatial dimension for internal pre-resampling (0 = full res)
    #[arg(long, default_value_t = 256)]
    work_max_dim: usize,

    /// Random seed for k-means++
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Use wgpu GPU compute acceleration (reuses one GPU context across all frames)
    #[arg(long)]
    gpu: bool,
}

fn probe_video_dimensions(path: &Path) -> Result<(usize, usize), Box<dyn std::error::Error>> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=s=x:p=0",
        ])
        .arg(path)
        .output()?;
    if !out.status.success() {
        return Err(format!(
            "ffprobe failed: {}",
            String::from_utf8_lossy(&out.stderr)
        )
        .into());
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let trimmed = text.trim();
    let (w_str, h_str) = trimmed
        .split_once('x')
        .ok_or_else(|| format!("Unexpected ffprobe output: {trimmed:?}"))?;
    Ok((w_str.parse()?, h_str.parse()?))
}

fn decode_video_rgba(
    path: &Path,
    fps: f64,
    work_w: usize,
    work_h: usize,
) -> Result<Vec<Vec<u8>>, Box<dyn std::error::Error>> {
    let vf = format!("fps={fps},scale={work_w}:{work_h}:flags=area");
    let mut child = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args([
            "-vf",
            &vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    let mut stdout = child.stdout.take().ok_or("Failed to capture ffmpeg stdout")?;
    let frame_bytes = work_w * work_h * 4;
    let mut frames = Vec::new();
    let mut buf = vec![0u8; frame_bytes];

    loop {
        let mut read_total = 0;
        while read_total < frame_bytes {
            let n = stdout.read(&mut buf[read_total..])?;
            if n == 0 {
                break;
            }
            read_total += n;
        }
        if read_total < frame_bytes {
            break;
        }
        frames.push(buf.clone());
    }

    let status = child.wait()?;
    if !status.success() {
        let mut err_str = String::new();
        if let Some(mut se) = child.stderr {
            let _ = se.read_to_string(&mut err_str);
        }
        return Err(format!("ffmpeg decode failed: {err_str}").into());
    }
    if frames.is_empty() {
        return Err("No frames decoded from input video".into());
    }
    Ok(frames)
}

fn scale_u8_nn(src: &[u8], w: usize, h: usize, scale: usize) -> Vec<u8> {
    if scale <= 1 {
        return src.to_vec();
    }
    let sw = w * scale;
    let sh = h * scale;
    let mut out = vec![0u8; sw * sh];
    for y in 0..sh {
        let sy = y / scale;
        for x in 0..sw {
            out[y * sw + x] = src[sy * w + (x / scale)];
        }
    }
    out
}

fn scale_rgb_nn(rgba: &[u8], w: usize, h: usize, scale: usize, pad_w: usize, pad_h: usize) -> Vec<u8> {
    let sw = w * scale;
    let sh = h * scale;
    let ew = sw + pad_w;
    let eh = sh + pad_h;
    let mut out = Vec::with_capacity(ew * eh * 3);
    for y in 0..eh {
        let sy = (y.min(sh - 1)) / scale;
        for x in 0..ew {
            let sx = (x.min(sw - 1)) / scale;
            let off = (sy * w + sx) * 4;
            out.extend_from_slice(&rgba[off..off + 3]);
        }
    }
    out
}

fn save_gif(
    out: &VideoOutput,
    path: &Path,
    fps: f64,
    scale: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let shared_pal = out
        .shared_palette
        .as_ref()
        .ok_or("GIF output requires a shared palette")?;
    let mut flat_pal = Vec::with_capacity(shared_pal.len() * 3);
    for c in shared_pal {
        flat_pal.extend_from_slice(c);
    }

    let sw = (out.width * scale) as u16;
    let sh = (out.height * scale) as u16;
    let delay_cs = ((100.0 / fps).round() as u16).max(1);

    let file = File::create(path)?;
    let mut encoder = gif::Encoder::new(BufWriter::new(file), sw, sh, &flat_pal)?;
    encoder.set_repeat(gif::Repeat::Infinite)?;

    for f in &out.frames {
        let idx = f.indices.as_ref().ok_or("Missing palette indices")?;
        let scaled = scale_u8_nn(idx, out.width, out.height, scale);
        let mut frame = gif::Frame::from_indexed_pixels(sw, sh, scaled, None);
        frame.delay = delay_cs;
        frame.dispose = gif::DisposalMethod::Background;
        encoder.write_frame(&frame)?;
    }
    Ok(())
}

fn save_apng(
    out: &VideoOutput,
    path: &Path,
    fps: f64,
    scale: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let sw = (out.width * scale) as u32;
    let sh = (out.height * scale) as u32;
    let delay_ms = ((1000.0 / fps).round() as u16).max(1);

    let file = File::create(path)?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), sw, sh);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_animated(out.frames.len() as u32, 0)?;
    encoder.set_frame_delay(delay_ms, 1000)?;

    let use_indexed = out
        .shared_palette
        .as_ref()
        .is_some_and(|p| p.len() <= 256);

    if use_indexed {
        encoder.set_color(png::ColorType::Indexed);
        let pal = out.shared_palette.as_ref().unwrap();
        let mut flat_pal = Vec::with_capacity(pal.len() * 3);
        for c in pal {
            flat_pal.extend_from_slice(c);
        }
        encoder.set_palette(flat_pal);
        let mut writer = encoder.write_header()?;
        for f in &out.frames {
            let idx = f.indices.as_ref().unwrap();
            let scaled = scale_u8_nn(idx, out.width, out.height, scale);
            writer.write_image_data(&scaled)?;
        }
    } else {
        encoder.set_color(png::ColorType::Rgb);
        let mut writer = encoder.write_header()?;
        for f in &out.frames {
            let rgb = scale_rgb_nn(&f.rgba, out.width, out.height, scale, 0, 0);
            writer.write_image_data(&rgb)?;
        }
    }
    Ok(())
}

fn save_mp4(
    out: &VideoOutput,
    path: &Path,
    fps: f64,
    scale: usize,
    time_scale: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let sw = out.width * scale;
    let sh = out.height * scale;
    let pad_w = sw % 2;
    let pad_h = sh % 2;
    let ew = sw + pad_w;
    let eh = sh + pad_h;
    let out_fps = fps * time_scale as f64;

    let mut child = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{ew}x{eh}"),
            "-r",
            &format!("{out_fps:.4}"),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "medium",
        ])
        .arg(path)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    {
        let mut stdin = child.stdin.take().ok_or("Failed to open ffmpeg stdin")?;
        for f in &out.frames {
            let rgb = scale_rgb_nn(&f.rgba, out.width, out.height, scale, pad_w, pad_h);
            for _ in 0..time_scale {
                stdin.write_all(&rgb)?;
            }
        }
    }

    let status = child.wait()?;
    if !status.success() {
        let mut err_str = String::new();
        if let Some(mut se) = child.stderr {
            let _ = se.read_to_string(&mut err_str);
        }
        return Err(format!("ffmpeg encode failed: {err_str}").into());
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let ext = args
        .output
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    if !matches!(ext.as_str(), "gif" | "png" | "apng" | "mp4") {
        return Err(format!("Unsupported output format '.{ext}'. Use .gif, .png, .apng, or .mp4").into());
    }
    if args.scale < 1 || args.time_scale < 1 {
        return Err("--scale and --time-scale must be >= 1".into());
    }
    if args.time_scale > 1 && ext != "mp4" {
        return Err("--time-scale > 1 is only supported for .mp4 output".into());
    }
    if ext == "gif" {
        if !matches!(args.palette_mode, CliPaletteMode::Shared) {
            return Err("GIF output only supports --palette-mode shared".into());
        }
        if args.colors < 1 || args.colors > 256 {
            return Err("GIF output requires -K/--colors between 1 and 256".into());
        }
    }

    let (src_w, src_h) = probe_video_dimensions(&args.input)?;
    let (out_w, out_h) = match (args.width, args.height) {
        (None, None) => return Err("Specify at least one of -W/--width or -H/--height".into()),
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

    let req_dim = out_w.max(out_h) * 2;
    let max_dim = if args.work_max_dim > 0 {
        args.work_max_dim.max(req_dim)
    } else {
        0
    };
    let max_side = src_w.max(src_h);
    let (work_w, work_h) = if max_dim > 0 && max_side > max_dim {
        let ratio = max_dim as f64 / max_side as f64;
        (
            ((src_w as f64 * ratio).round() as usize).max(2),
            ((src_h as f64 * ratio).round() as usize).max(2),
        )
    } else {
        (src_w, src_h)
    };

    let raw_frames = decode_video_rgba(&args.input, args.fps, work_w, work_h)?;
    let frame_slices: Vec<&[u8]> = raw_frames.iter().map(|v| v.as_slice()).collect();

    let cfg = VideoConfig {
        base: PixelateConfig {
            out_width: out_w,
            out_height: out_h,
            palette_size: args.colors,
            max_iters: args.iters,
            strength: args.strength,
            exaggeration: args.exaggeration,
            smooth: !args.no_smooth,
            smoothness: args.smoothness,
            denoise: !args.no_denoise,
            denoise_radius: args.denoise_radius,
            sample_mode: match args.sample_mode {
                CliSampleMode::Kmeans => SampleMode::KMeans,
                CliSampleMode::Nearest => SampleMode::Nearest,
            },
            repeat_x: args.repeat_x,
            repeat_y: args.repeat_y,
            max_k: args.max_k,
            chroma_restore: args.chroma_restore,
            chroma_percentile: 75.0,
            alpha_threshold: 0.5,
            seed: args.seed,
        },
        palette_mode: match args.palette_mode {
            CliPaletteMode::Shared => PaletteMode::Shared,
            CliPaletteMode::PerFrame => PaletteMode::PerFrame,
        },
        repeat_t: args.repeat_t,
        temporal_smooth_passes: if args.no_smooth { 0 } else { 2 },
    };

    let result = if args.gpu {
        let gpu = pollster::block_on(pixelator_core::gpu::GpuContext::new())?;
        pollster::block_on(gpu.pixelate_video_frames(
            &frame_slices,
            work_w,
            work_h,
            false,
            &cfg,
        ))?
    } else {
        pixelate_video_frames(&frame_slices, work_w, work_h, false, &cfg)
    };

    match ext.as_str() {
        "gif" => save_gif(&result, &args.output, args.fps, args.scale)?,
        "png" | "apng" => save_apng(&result, &args.output, args.fps, args.scale)?,
        "mp4" => save_mp4(&result, &args.output, args.fps, args.scale, args.time_scale)?,
        _ => unreachable!(),
    }

    Ok(())
}
