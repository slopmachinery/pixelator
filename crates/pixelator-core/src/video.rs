//! Video pixelation pipeline built on top of the 2D core:
//! per-frame 2D info map & grid relaxation -> temporal grid smoothing ->
//! per-frame 2D color sampling -> shared or per-frame palette quantization.

use crate::color::{oklab_to_u8_rgb, srgb_to_oklab};
use crate::grid::{relax_sampling_grid, smooth_grids_temporally, SamplingGrid};
use crate::information::compute_information_map;
use crate::rng::Rng;
use crate::sampling::{
    quantize_palette, restore_palette_chroma, sample_colors, weighted_kmeans_pp,
};
use crate::PixelateConfig;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaletteMode {
    Shared,
    PerFrame,
}

#[derive(Clone, Debug)]
pub struct VideoConfig {
    pub base: PixelateConfig,
    pub palette_mode: PaletteMode,
    pub repeat_t: bool,
    pub temporal_smooth_passes: usize,
}

impl Default for VideoConfig {
    fn default() -> Self {
        Self {
            base: PixelateConfig::default(),
            palette_mode: PaletteMode::Shared,
            repeat_t: false,
            temporal_smooth_passes: 2,
        }
    }
}

#[derive(Clone, Debug)]
pub struct VideoFrameOutput {
    /// RGBA8 pixels (`width * height * 4`).
    pub rgba: Vec<u8>,
    /// Per-frame palette (Some when `palette_mode == PerFrame` and `palette_size > 0`).
    pub palette: Option<Vec<[u8; 3]>>,
    /// Palette indices (`width * height`) when `palette_size > 0`.
    pub indices: Option<Vec<u8>>,
}

#[derive(Clone, Debug)]
pub struct VideoOutput {
    pub width: usize,
    pub height: usize,
    pub has_alpha: bool,
    /// Global shared palette (Some when `palette_mode == Shared` and `palette_size > 0`).
    pub shared_palette: Option<Vec<[u8; 3]>>,
    pub frames: Vec<VideoFrameOutput>,
}

#[inline]
fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    let d2 = a[2] - b[2];
    d0 * d0 + d1 * d1 + d2 * d2
}

fn convert_frame_to_oklab(
    src_rgba: &[u8],
    has_alpha: bool,
) -> (Vec<[f32; 3]>, Option<Vec<f32>>) {
    let n = src_rgba.len() / 4;
    let mut oklab = Vec::with_capacity(n);
    let mut alpha = if has_alpha {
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
        if let Some(av) = alpha.as_mut() {
            av.push(chunk[3] as f32 * INV_255);
        }
    }
    (oklab, alpha)
}

/// Pixelate a sequence of RGBA8 frames (`frames_rgba[t].len() == in_w * in_h * 4`).
pub fn pixelate_video_frames(
    frames_rgba: &[&[u8]],
    in_w: usize,
    in_h: usize,
    has_alpha: bool,
    cfg: &VideoConfig,
) -> VideoOutput {
    let t_len = frames_rgba.len();
    let base = &cfg.base;
    let out_w = base.out_width;
    let out_h = base.out_height;

    if t_len == 0 {
        return VideoOutput {
            width: out_w,
            height: out_h,
            has_alpha,
            shared_palette: None,
            frames: vec![],
        };
    }

    // 1. Per-frame OKLab conversion, 2D info map, and 2D grid relaxation
    let process_frame_grid = |src: &&[u8]| -> (Vec<[f32; 3]>, Option<Vec<f32>>, SamplingGrid) {
        let (oklab, alpha) = convert_frame_to_oklab(src, has_alpha);
        let info_map = compute_information_map(
            &oklab,
            alpha.as_deref(),
            in_w,
            in_h,
            if base.denoise { base.denoise_radius } else { 0 },
            base.exaggeration as f32,
            base.repeat_x,
            base.repeat_y,
        );
        let grid = relax_sampling_grid(
            &info_map,
            in_w,
            in_h,
            out_w,
            out_h,
            base.max_iters,
            base.strength,
            if base.smooth { base.smoothness } else { 0.0 },
            base.exaggeration,
            base.repeat_x,
            base.repeat_y,
        );
        (oklab, alpha, grid)
    };

    #[cfg(feature = "rayon")]
    let per_frame: Vec<_> = frames_rgba.par_iter().map(process_frame_grid).collect();
    #[cfg(not(feature = "rayon"))]
    let per_frame: Vec<_> = frames_rgba.iter().map(process_frame_grid).collect();

    let mut oklabs = Vec::with_capacity(t_len);
    let mut alphas = Vec::with_capacity(t_len);
    let mut grids = Vec::with_capacity(t_len);
    for (o, a, g) in per_frame {
        oklabs.push(o);
        alphas.push(a);
        grids.push(g);
    }

    // 2. Temporal grid smoothing (reduces frame-to-frame jitter on static backgrounds)
    if base.smooth && cfg.temporal_smooth_passes > 0 {
        smooth_grids_temporally(
            &mut grids,
            in_w,
            in_h,
            base.smoothness,
            cfg.temporal_smooth_passes,
            base.repeat_x,
            base.repeat_y,
            cfg.repeat_t,
        );
    }

    // 3. Per-frame 2D color sampling
    let sample_frame = |t: usize| -> (Vec<[f32; 3]>, Option<Vec<bool>>) {
        sample_colors(
            &oklabs[t],
            alphas[t].as_deref(),
            in_w,
            in_h,
            &grids[t],
            base.sample_mode,
            base.max_k,
            base.alpha_threshold,
            base.repeat_x,
            base.repeat_y,
            base.seed.wrapping_add((t as u64).wrapping_mul(0x517C_C1B7)),
        )
    };

    #[cfg(feature = "rayon")]
    let sampled_frames: Vec<_> = (0..t_len).into_par_iter().map(sample_frame).collect();
    #[cfg(not(feature = "rayon"))]
    let sampled_frames: Vec<_> = (0..t_len).map(sample_frame).collect();

    drop(oklabs);
    drop(alphas);
    drop(grids);

    // 4. Palette quantization
    quantize_sampled_video_frames(sampled_frames, out_w, out_h, has_alpha, cfg)
}

/// Quantize already-sampled per-frame OKLab buffers into a `VideoOutput`.
pub fn quantize_sampled_video_frames(
    sampled_frames: Vec<(Vec<[f32; 3]>, Option<Vec<bool>>)>,
    out_w: usize,
    out_h: usize,
    has_alpha: bool,
    cfg: &VideoConfig,
) -> VideoOutput {
    let t_len = sampled_frames.len();
    let base = &cfg.base;
    let n_out = out_w * out_h;

    if base.palette_size == 0 {
        let frames = sampled_frames
            .into_iter()
            .map(|(raw, t_mask)| {
                let mut rgba = Vec::with_capacity(n_out * 4);
                for i in 0..n_out {
                    if t_mask.as_ref().is_some_and(|m| m[i]) {
                        rgba.extend_from_slice(&[0, 0, 0, 0]);
                    } else {
                        let c = oklab_to_u8_rgb(raw[i]);
                        rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
                    }
                }
                VideoFrameOutput {
                    rgba,
                    palette: None,
                    indices: None,
                }
            })
            .collect();
        return VideoOutput {
            width: out_w,
            height: out_h,
            has_alpha,
            shared_palette: None,
            frames,
        };
    }

    match cfg.palette_mode {
        PaletteMode::PerFrame => {
            let quant_frame = |t: usize| -> VideoFrameOutput {
                let (ref raw, ref t_mask) = sampled_frames[t];
                let q = quantize_palette(
                    raw,
                    base.palette_size,
                    t_mask.as_deref(),
                    base.chroma_restore,
                    base.chroma_percentile,
                    base.seed.wrapping_add(t as u64),
                );
                let mut rgba = Vec::with_capacity(n_out * 4);
                for i in 0..n_out {
                    if t_mask.as_ref().is_some_and(|m| m[i]) {
                        rgba.extend_from_slice(&[0, 0, 0, 0]);
                    } else {
                        let c = q.rgb[i];
                        rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
                    }
                }
                VideoFrameOutput {
                    rgba,
                    palette: q.palette,
                    indices: q.indices,
                }
            };

            #[cfg(feature = "rayon")]
            let frames: Vec<_> = (0..t_len).into_par_iter().map(quant_frame).collect();
            #[cfg(not(feature = "rayon"))]
            let frames: Vec<_> = (0..t_len).map(quant_frame).collect();

            VideoOutput {
                width: out_w,
                height: out_h,
                has_alpha,
                shared_palette: None,
                frames,
            }
        }
        PaletteMode::Shared => {
            let k_opaque = if has_alpha {
                base.palette_size.saturating_sub(1)
            } else {
                base.palette_size
            };

            // Gather all opaque pixels across all frames
            let mut all_opaque: Vec<[f32; 3]> = Vec::new();
            for (raw, t_mask) in &sampled_frames {
                if let Some(m) = t_mask {
                    for i in 0..n_out {
                        if !m[i] {
                            all_opaque.push(raw[i]);
                        }
                    }
                } else {
                    all_opaque.extend_from_slice(raw);
                }
            }

            if all_opaque.is_empty() || k_opaque == 0 {
                let shared_pal = vec![[0u8; 3]; base.palette_size.max(1)];
                let frames = (0..t_len)
                    .map(|_| VideoFrameOutput {
                        rgba: vec![0u8; n_out * 4],
                        palette: None,
                        indices: Some(vec![0u8; n_out]),
                    })
                    .collect();
                return VideoOutput {
                    width: out_w,
                    height: out_h,
                    has_alpha,
                    shared_palette: Some(shared_pal),
                    frames,
                };
            }

            // Subsample up to 50,000 pixels for fast global k-means++ fitting
            let mut rng = Rng::new(base.seed);
            let fit_pts: Vec<[f32; 3]> = if all_opaque.len() > 50_000 {
                let step = all_opaque.len() as f64 / 50_000.0;
                (0..50_000)
                    .map(|i| all_opaque[((i as f64) * step) as usize])
                    .collect()
            } else {
                all_opaque.clone()
            };
            let fit_w = vec![1.0f32; fit_pts.len()];
            let (mut centers, fit_labels) =
                weighted_kmeans_pp(&fit_pts, &fit_w, k_opaque, &mut rng, 25);

            if base.chroma_restore > 0.0 {
                restore_palette_chroma(
                    &mut centers,
                    &fit_pts,
                    &fit_labels,
                    base.chroma_restore,
                    base.chroma_percentile,
                );
            }

            let mut shared_palette = Vec::with_capacity(centers.len() + usize::from(has_alpha));
            if has_alpha {
                shared_palette.push([0, 0, 0]); // Index 0 = transparent
            }
            for c in &centers {
                shared_palette.push(oklab_to_u8_rgb(*c));
            }

            let idx_offset = usize::from(has_alpha);
            let map_frame = |t: usize| -> VideoFrameOutput {
                let (ref raw, ref t_mask) = sampled_frames[t];
                let mut indices = vec![0u8; n_out];
                let mut rgba = Vec::with_capacity(n_out * 4);
                for i in 0..n_out {
                    if t_mask.as_ref().is_some_and(|m| m[i]) {
                        indices[i] = 0;
                        rgba.extend_from_slice(&[0, 0, 0, 0]);
                    } else {
                        let p = raw[i];
                        let mut best_c = 0;
                        let mut best_d = dist_sq(p, centers[0]);
                        for (c, &ctr) in centers.iter().enumerate().skip(1) {
                            let d = dist_sq(p, ctr);
                            if d < best_d {
                                best_d = d;
                                best_c = c;
                            }
                        }
                        let pal_idx = (best_c + idx_offset).min(255);
                        indices[i] = pal_idx as u8;
                        let rgb = shared_palette[pal_idx];
                        rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                    }
                }
                VideoFrameOutput {
                    rgba,
                    palette: None,
                    indices: Some(indices),
                }
            };

            #[cfg(feature = "rayon")]
            let frames: Vec<_> = (0..t_len).into_par_iter().map(map_frame).collect();
            #[cfg(not(feature = "rayon"))]
            let frames: Vec<_> = (0..t_len).map(map_frame).collect();

            VideoOutput {
                width: out_w,
                height: out_h,
                has_alpha,
                shared_palette: Some(shared_palette),
                frames,
            }
        }
    }
}
