//! Pixelator Core: Information-adaptive pixel art engine in pure Rust.
//!
//! Designed for zero-dependency execution on both native CPUs (with optional `rayon`
//! parallelism) and `wasm32-unknown-unknown` in the browser.

pub mod color;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod grid;
pub mod information;
pub mod rng;
pub mod sampling;
pub mod video;

use crate::color::srgb_to_oklab;
use crate::grid::{relax_sampling_grid, SamplingGrid};
use crate::information::compute_information_map;
use crate::sampling::{quantize_palette, sample_colors, SampleMode};

#[derive(Clone, Debug)]
pub struct PixelateConfig {
    pub out_width: usize,
    pub out_height: usize,
    pub palette_size: usize,
    pub max_iters: usize,
    pub strength: f64,
    pub exaggeration: f64,
    pub smooth: bool,
    pub smoothness: f64,
    pub denoise: bool,
    pub denoise_radius: usize,
    pub sample_mode: SampleMode,
    pub repeat_x: bool,
    pub repeat_y: bool,
    pub max_k: usize,
    pub chroma_restore: f32,
    pub chroma_percentile: f32,
    pub alpha_threshold: f32,
    pub seed: u64,
}

impl Default for PixelateConfig {
    fn default() -> Self {
        Self {
            out_width: 64,
            out_height: 64,
            palette_size: 16,
            max_iters: 40,
            strength: 0.35,
            exaggeration: 1.0,
            smooth: true,
            smoothness: 0.15,
            denoise: true,
            denoise_radius: 1,
            sample_mode: SampleMode::KMeans,
            repeat_x: false,
            repeat_y: false,
            max_k: 6,
            chroma_restore: 1.0,
            chroma_percentile: 75.0,
            alpha_threshold: 0.5,
            seed: 42,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PixelateOutput {
    pub width: usize,
    pub height: usize,
    /// Output RGBA pixels (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
    /// True if input had an alpha channel (index 0 = transparent when indexed).
    pub has_alpha: bool,
    /// Optional indexed palette (`K` RGB entries; index 0 is transparent if `has_alpha`).
    pub palette: Option<Vec<[u8; 3]>>,
    /// Optional palette indices (`width * height` bytes).
    pub indices: Option<Vec<u8>>,
    /// Intermediate outputs for debugging / UI overlays.
    pub info_map: Vec<f32>,
    pub grid: SamplingGrid,
    pub raw_oklab: Vec<[f32; 3]>,
}

/// Run the full 2D pixelation pipeline on an RGBA8 buffer (`in_width * in_height * 4`).
pub fn pixelate_rgba(
    src_rgba: &[u8],
    in_width: usize,
    in_height: usize,
    has_alpha: bool,
    cfg: &PixelateConfig,
) -> PixelateOutput {
    let n = in_width * in_height;
    assert_eq!(src_rgba.len(), n * 4, "src_rgba length mismatch");

    let mut oklab = Vec::with_capacity(n);
    let mut alpha_vec = if has_alpha {
        Some(Vec::with_capacity(n))
    } else {
        None
    };

    const INV_255: f32 = 1.0 / 255.0;
    for chunk in src_rgba.chunks_exact(4) {
        oklab.push(srgb_to_oklab([
            chunk[0] as f32 * INV_255,
            chunk[1] as f32 * INV_255,
            chunk[2] as f32 * INV_255,
        ]));
        if let Some(av) = alpha_vec.as_mut() {
            av.push(chunk[3] as f32 * INV_255);
        }
    }

    let info_map = compute_information_map(
        &oklab,
        alpha_vec.as_deref(),
        in_width,
        in_height,
        if cfg.denoise { cfg.denoise_radius } else { 0 },
        cfg.exaggeration as f32,
        cfg.repeat_x,
        cfg.repeat_y,
    );

    let grid = relax_sampling_grid(
        &info_map,
        in_width,
        in_height,
        cfg.out_width,
        cfg.out_height,
        cfg.max_iters,
        cfg.strength,
        if cfg.smooth { cfg.smoothness } else { 0.0 },
        cfg.exaggeration,
        cfg.repeat_x,
        cfg.repeat_y,
    );

    let (raw_oklab, transparent_mask) = sample_colors(
        &oklab,
        alpha_vec.as_deref(),
        in_width,
        in_height,
        &grid,
        cfg.sample_mode,
        cfg.max_k,
        cfg.alpha_threshold,
        cfg.repeat_x,
        cfg.repeat_y,
        cfg.seed,
    );

    let quant = quantize_palette(
        &raw_oklab,
        cfg.palette_size,
        transparent_mask.as_deref(),
        cfg.chroma_restore,
        cfg.chroma_percentile,
        cfg.seed,
    );

    let n_out = cfg.out_width * cfg.out_height;
    let mut rgba = Vec::with_capacity(n_out * 4);
    for i in 0..n_out {
        let is_trans = transparent_mask.as_ref().is_some_and(|m| m[i]);
        if is_trans {
            rgba.extend_from_slice(&[0, 0, 0, 0]);
        } else {
            let c = quant.rgb[i];
            rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
        }
    }

    PixelateOutput {
        width: cfg.out_width,
        height: cfg.out_height,
        rgba,
        has_alpha,
        palette: quant.palette,
        indices: quant.indices,
        info_map,
        grid,
        raw_oklab,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::oklab_to_srgb;

    #[test]
    fn oklab_round_trip() {
        let mut rng = rng::Rng::new(123);
        for _ in 0..200 {
            let srgb = [
                rng.next_f64() as f32,
                rng.next_f64() as f32,
                rng.next_f64() as f32,
            ];
            let rt = oklab_to_srgb(srgb_to_oklab(srgb));
            for c in 0..3 {
                assert!((srgb[c] - rt[c]).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn alpha_sprite_transparent_index_zero() {
        let (w, h) = (64, 64);
        let mut rgba = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 4;
                let dx = x as f32 - 32.0;
                let dy = y as f32 - 32.0;
                if dx * dx + dy * dy < 20.0 * 20.0 {
                    rgba[idx..idx + 4].copy_from_slice(&[240, 80, 40, 255]);
                } else {
                    // Hidden magenta garbage in transparent region
                    rgba[idx..idx + 4].copy_from_slice(&[255, 0, 255, 0]);
                }
            }
        }
        let cfg = PixelateConfig {
            out_width: 16,
            out_height: 16,
            palette_size: 4,
            ..Default::default()
        };
        let out = pixelate_rgba(&rgba, w, h, true, &cfg);
        let indices = out.indices.as_ref().unwrap();
        assert_eq!(indices[0], 0);
        assert_eq!(out.rgba[3], 0);
        assert!(indices[8 * 16 + 8] > 0);
        assert_eq!(out.rgba[(8 * 16 + 8) * 4 + 3], 255);
    }

    #[test]
    fn video_shared_and_per_frame_modes() {
        let (w, h) = (32, 32);
        let mut f0 = vec![0u8; w * h * 4];
        let mut f1 = vec![0u8; w * h * 4];
        for i in 0..(w * h) {
            f0[i * 4..i * 4 + 4].copy_from_slice(&[200, 60, 40, 255]);
            f1[i * 4..i * 4 + 4].copy_from_slice(&[40, 180, 90, 255]);
        }
        let slices: [&[u8]; 2] = [&f0, &f1];

        let mut cfg = video::VideoConfig::default();
        cfg.base.out_width = 8;
        cfg.base.out_height = 8;
        cfg.base.palette_size = 4;
        cfg.repeat_t = true;

        let out_shared = video::pixelate_video_frames(&slices, w, h, false, &cfg);
        assert_eq!(out_shared.frames.len(), 2);
        assert!(out_shared.shared_palette.is_some());

        cfg.palette_mode = video::PaletteMode::PerFrame;
        let out_pf = video::pixelate_video_frames(&slices, w, h, false, &cfg);
        assert_eq!(out_pf.frames.len(), 2);
        assert!(out_pf.shared_palette.is_none());
        assert!(out_pf.frames[0].palette.is_some());
    }
}
