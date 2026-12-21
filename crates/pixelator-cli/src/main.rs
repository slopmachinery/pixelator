mod server;

use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};

use clap::{Parser, ValueEnum};
use image::{ColorType, DynamicImage, GenericImageView, ImageBuffer, Rgba};
use pixelator_core::gpu::GpuContext;
use pixelator_core::sampling::SampleMode;
use pixelator_core::{pixelate_rgba, PixelateConfig, PixelateOutput};

use crate::server::{run_server, ServerProtocol};

#[derive(Clone, Copy, ValueEnum)]
enum CliSampleMode {
    Kmeans,
    Nearest,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliProtocol {
    Json,
    Msgpack,
}

#[derive(Parser)]
#[command(
    name = "pixelator-rs",
    about = "Information-adaptive pixel art converter (Rust CLI & JSON/MessagePack/SHM server)"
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

    /// Run persistent stdin/stdout server mode (initializes once, serves multiple jobs)
    #[arg(long)]
    serve: bool,

    /// Wire protocol for --serve mode: json (NDJSON) or msgpack (4-byte length-prefixed)
    #[arg(long, value_enum, default_value_t = CliProtocol::Json)]
    protocol: CliProtocol,
}

pub(crate) fn has_alpha_channel(img: &DynamicImage) -> bool {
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

pub(crate) fn save_output(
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    if args.serve {
        let proto = match args.protocol {
            CliProtocol::Json => ServerProtocol::Json,
            CliProtocol::Msgpack => ServerProtocol::Msgpack,
        };
        return run_server(args.gpu, proto);
    }

    let input = args
        .input
        .ok_or("Missing required argument: <INPUT> (or pass --serve)")?;
    let output = args
        .output
        .ok_or("Missing required option: -o/--output (or pass --serve)")?;

    if args.scale < 1 {
        return Err("--scale must be >= 1".into());
    }

    let img = image::open(&input)?;
    let (src_w, src_h) = img.dimensions();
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

    let has_alpha = has_alpha_channel(&img);
    let rgba = img.to_rgba8();

    let cfg = PixelateConfig {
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
        alpha_threshold: args.alpha_threshold,
        seed: args.seed,
    };

    let out = if args.gpu {
        let gpu = pollster::block_on(GpuContext::new())?;
        pollster::block_on(gpu.pixelate_rgba(
            rgba.as_raw(),
            src_w as usize,
            src_h as usize,
            has_alpha,
            &cfg,
        ))?
    } else {
        pixelate_rgba(rgba.as_raw(), src_w as usize, src_h as usize, has_alpha, &cfg)
    };
    save_output(&output, &out, args.scale)?;
    Ok(())
}
