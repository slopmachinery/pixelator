use std::fs::{self, File};
use std::io::{self, BufRead, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, ValueEnum};
use image::{ColorType, DynamicImage, GenericImageView, ImageBuffer, Rgba};
use pixelator_core::gpu::GpuContext;
use pixelator_core::sampling::SampleMode;
use pixelator_core::{pixelate_rgba, PixelateConfig, PixelateOutput};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, ValueEnum)]
enum CliSampleMode {
    Kmeans,
    Nearest,
}

#[derive(Parser)]
#[command(
    name = "pixelator-rs",
    about = "Information-adaptive pixel art converter (Rust native CLI & NDJSON server)"
)]
struct Args {
    /// Input raster image path (required unless --serve is specified)
    input: Option<PathBuf>,

    /// Output width in pixels (auto-calculated from --height if omitted)
    #[arg(short = 'W', long)]
    width: Option<usize>,

    /// Output height in pixels (auto-calculated from --width if omitted)
    #[arg(short = 'H', long)]
    height: Option<usize>,

    /// Palette size (0 to disable palette quantization)
    #[arg(short = 'K', long, default_value_t = 16)]
    colors: usize,

    /// Output image path (required unless --serve is specified)
    #[arg(short = 'o', long)]
    output: Option<PathBuf>,

    /// Nearest-neighbor output scale factor
    #[arg(short = 's', long, default_value_t = 1)]
    scale: usize,

    /// Max iterations for sampling grid relaxation
    #[arg(long, default_value_t = 40)]
    iters: usize,

    /// Repulsion strength for grid relaxation
    #[arg(long, default_value_t = 0.35)]
    strength: f64,

    /// Global object-scale exaggeration (1.0 = default, >1.0 more extreme, 0.0 = uniform)
    #[arg(short = 'e', long, default_value_t = 1.0)]
    exaggeration: f64,

    /// Disable grid Laplacian smoothing (default: on)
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

    /// Wrap horizontally (cylindrical topology along X)
    #[arg(long)]
    repeat_x: bool,

    /// Wrap vertically (cylindrical topology along Y)
    #[arg(long)]
    repeat_y: bool,

    /// Color sampling strategy per cell
    #[arg(long, value_enum, default_value_t = CliSampleMode::Kmeans)]
    sample_mode: CliSampleMode,

    /// Max local clusters per cell in kmeans mode
    #[arg(long, default_value_t = 6)]
    max_k: usize,

    /// Restore OKLch palette chroma toward pre-quantization pixels (0.0 = off)
    #[arg(long, default_value_t = 1.0)]
    chroma_restore: f32,

    /// Alpha threshold in [0, 1] below which pixels become transparent index 0
    #[arg(long, default_value_t = 0.5)]
    alpha_threshold: f32,

    /// Random seed for k-means++
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Use wgpu GPU compute acceleration (DX12 / Vulkan / Metal)
    #[arg(long)]
    gpu: bool,

    /// Run persistent stdin/stdout JSON-Lines server mode (initializes once, serves multiple jobs)
    #[arg(long)]
    serve: bool,
}

#[derive(Deserialize)]
struct ServerRequest {
    #[serde(default)]
    cmd: Option<String>,
    #[serde(default)]
    input: Option<PathBuf>,
    #[serde(default)]
    output: Option<PathBuf>,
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

#[derive(Serialize)]
struct ServerResponse {
    status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    gpu: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pong: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    width: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    height: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    elapsed_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    message: Option<String>,
}

fn has_alpha_channel(img: &DynamicImage) -> bool {
    matches!(
        img.color(),
        ColorType::Rgba8
            | ColorType::Rgba16
            | ColorType::Rgba32F
            | ColorType::La8
            | ColorType::La16
    )
}

fn scale_indices_nn(indices: &[u8], w: usize, h: usize, scale: usize) -> Vec<u8> {
    if scale <= 1 {
        return indices.to_vec();
    }
    let sw = w * scale;
    let sh = h * scale;
    let mut out = vec![0u8; sw * sh];
    for y in 0..sh {
        let sy = y / scale;
        for x in 0..sw {
            out[y * sw + x] = indices[sy * w + (x / scale)];
        }
    }
    out
}

fn save_indexed_alpha_png(
    path: &Path,
    indices: &[u8],
    palette: &[[u8; 3]],
    width: usize,
    height: usize,
    scale: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let scaled_idx = scale_indices_nn(indices, width, height, scale);
    let sw = (width * scale) as u32;
    let sh = (height * scale) as u32;

    let file = File::create(path)?;
    let w = BufWriter::new(file);
    let mut encoder = png::Encoder::new(w, sw, sh);
    encoder.set_color(png::ColorType::Indexed);
    encoder.set_depth(png::BitDepth::Eight);

    let mut flat_pal = Vec::with_capacity(palette.len() * 3);
    for c in palette {
        flat_pal.extend_from_slice(c);
    }
    encoder.set_palette(flat_pal);
    encoder.set_trns(vec![0u8]);

    let mut writer = encoder.write_header()?;
    writer.write_image_data(&scaled_idx)?;
    Ok(())
}

fn save_output(
    path: &Path,
    out: &PixelateOutput,
    scale: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let is_png = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("png"));

    if out.has_alpha && is_png {
        if let (Some(indices), Some(palette)) = (&out.indices, &out.palette) {
            if palette.len() <= 256 {
                return save_indexed_alpha_png(
                    path, indices, palette, out.width, out.height, scale,
                );
            }
        }
    }

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let img: ImageBuffer<Rgba<u8>, Vec<u8>> =
        ImageBuffer::from_raw(out.width as u32, out.height as u32, out.rgba.clone())
            .ok_or("Failed to construct output RGBA buffer")?;

    let final_img = if scale > 1 {
        image::imageops::resize(
            &img,
            (out.width * scale) as u32,
            (out.height * scale) as u32,
            image::imageops::FilterType::Nearest,
        )
    } else {
        img
    };

    if out.has_alpha {
        final_img.save(path)?;
    } else {
        DynamicImage::ImageRgba8(final_img).to_rgb8().save(path)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_one_job(
    input: &Path,
    output: &Path,
    width: Option<usize>,
    height: Option<usize>,
    scale: usize,
    mut cfg: PixelateConfig,
    gpu: Option<&GpuContext>,
) -> Result<(usize, usize), Box<dyn std::error::Error>> {
    if scale < 1 {
        return Err("scale must be >= 1".into());
    }
    let img = image::open(input)?;
    let (src_w, src_h) = img.dimensions();
    let (out_w, out_h) = match (width, height) {
        (None, None) => return Err("Specify at least one of width or height".into()),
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
    cfg.out_width = out_w;
    cfg.out_height = out_h;

    let has_alpha = has_alpha_channel(&img);
    let rgba = img.to_rgba8();

    let out = if let Some(ctx) = gpu {
        pollster::block_on(ctx.pixelate_rgba(
            rgba.as_raw(),
            src_w as usize,
            src_h as usize,
            has_alpha,
            &cfg,
        ))?
    } else {
        pixelate_rgba(rgba.as_raw(), src_w as usize, src_h as usize, has_alpha, &cfg)
    };
    save_output(output, &out, scale)?;
    Ok((out_w, out_h))
}

fn write_json_line(out: &mut impl Write, resp: &ServerResponse) -> io::Result<()> {
    serde_json::to_writer(&mut *out, resp)?;
    out.write_all(b"\n")?;
    out.flush()
}

fn run_server(use_gpu: bool) -> Result<(), Box<dyn std::error::Error>> {
    let gpu = if use_gpu {
        Some(pollster::block_on(GpuContext::new())?)
    } else {
        None
    };

    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();

    write_json_line(
        &mut stdout,
        &ServerResponse {
            status: "ready",
            gpu: Some(gpu.is_some()),
            pong: None,
            width: None,
            height: None,
            elapsed_ms: None,
            output: None,
            message: None,
        },
    )?;

    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let req: ServerRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                write_json_line(
                    &mut stdout,
                    &ServerResponse {
                        status: "error",
                        gpu: None,
                        pong: None,
                        width: None,
                        height: None,
                        elapsed_ms: None,
                        output: None,
                        message: Some(format!("Invalid JSON request: {e}")),
                    },
                )?;
                continue;
            }
        };

        if let Some(cmd) = req.cmd.as_deref() {
            match cmd {
                "ping" => {
                    write_json_line(
                        &mut stdout,
                        &ServerResponse {
                            status: "ok",
                            gpu: None,
                            pong: Some(true),
                            width: None,
                            height: None,
                            elapsed_ms: None,
                            output: None,
                            message: None,
                        },
                    )?;
                    continue;
                }
                "quit" | "exit" => {
                    write_json_line(
                        &mut stdout,
                        &ServerResponse {
                            status: "bye",
                            gpu: None,
                            pong: None,
                            width: None,
                            height: None,
                            elapsed_ms: None,
                            output: None,
                            message: None,
                        },
                    )?;
                    break;
                }
                other => {
                    write_json_line(
                        &mut stdout,
                        &ServerResponse {
                            status: "error",
                            gpu: None,
                            pong: None,
                            width: None,
                            height: None,
                            elapsed_ms: None,
                            output: None,
                            message: Some(format!("Unknown cmd: {other:?}")),
                        },
                    )?;
                    continue;
                }
            }
        }

        let (Some(input), Some(output)) = (req.input.as_deref(), req.output.as_deref()) else {
            write_json_line(
                &mut stdout,
                &ServerResponse {
                    status: "error",
                    gpu: None,
                    pong: None,
                    width: None,
                    height: None,
                    elapsed_ms: None,
                    output: None,
                    message: Some("Request must specify both 'input' and 'output'".to_string()),
                },
            )?;
            continue;
        };

        let sample_mode = match req.sample_mode.as_str() {
            "nearest" => SampleMode::Nearest,
            _ => SampleMode::KMeans,
        };

        let cfg = PixelateConfig {
            out_width: 1,
            out_height: 1,
            palette_size: req.colors,
            max_iters: req.iters,
            strength: req.strength,
            exaggeration: req.exaggeration,
            smooth: req.smooth,
            smoothness: req.smoothness,
            denoise: req.denoise,
            denoise_radius: req.denoise_radius,
            sample_mode,
            repeat_x: req.repeat_x,
            repeat_y: req.repeat_y,
            max_k: req.max_k,
            chroma_restore: req.chroma_restore,
            chroma_percentile: 75.0,
            alpha_threshold: req.alpha_threshold,
            seed: req.seed,
        };

        let t0 = Instant::now();
        match run_one_job(input, output, req.width, req.height, req.scale, cfg, gpu.as_ref()) {
            Ok((ow, oh)) => {
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                write_json_line(
                    &mut stdout,
                    &ServerResponse {
                        status: "ok",
                        gpu: None,
                        pong: None,
                        width: Some(ow),
                        height: Some(oh),
                        elapsed_ms: Some((elapsed_ms * 10.0).round() / 10.0),
                        output: Some(output.display().to_string()),
                        message: None,
                    },
                )?;
            }
            Err(e) => {
                write_json_line(
                    &mut stdout,
                    &ServerResponse {
                        status: "error",
                        gpu: None,
                        pong: None,
                        width: None,
                        height: None,
                        elapsed_ms: None,
                        output: None,
                        message: Some(e.to_string()),
                    },
                )?;
            }
        }
    }

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    if args.serve {
        return run_server(args.gpu);
    }

    let input = args
        .input
        .ok_or("Missing required argument: <INPUT> (or pass --serve)")?;
    let output = args
        .output
        .ok_or("Missing required option: -o/--output (or pass --serve)")?;

    let gpu = if args.gpu {
        Some(pollster::block_on(GpuContext::new())?)
    } else {
        None
    };

    let cfg = PixelateConfig {
        out_width: 1,
        out_height: 1,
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
        alpha_threshold: args.alpha_threshold,
        seed: args.seed,
    };

    run_one_job(&input, &output, args.width, args.height, args.scale, cfg, gpu.as_ref())?;
    Ok(())
}
