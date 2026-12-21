//! Browser WASM bindings for pixelator-core.

use pixelator_core::color::srgb_to_oklab;
use pixelator_core::grid::{relax_sampling_grid, smooth_grids_temporally};
use pixelator_core::information::compute_information_map;
use pixelator_core::sampling::{quantize_palette, sample_colors, SampleMode};
use pixelator_core::video::{
    pixelate_video_frames, quantize_sampled_video_frames, PaletteMode, VideoConfig, VideoOutput,
};
use pixelator_core::{pixelate_rgba, PixelateConfig};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;

/// Invoke an optional JS progress callback `on_progress(stage: string, ratio: number)`.
/// If the callback returns a Promise (e.g. awaiting `requestAnimationFrame`), awaits it
/// so the browser can repaint the progress bar before the next compute stage begins.
async fn report_progress(cb: &Option<js_sys::Function>, stage: &str, progress: f64) {
    if let Some(f) = cb {
        if let Ok(ret) = f.call2(
            &JsValue::NULL,
            &JsValue::from_str(stage),
            &JsValue::from_f64(progress),
        ) {
            if let Ok(promise) = ret.dyn_into::<js_sys::Promise>() {
                let _ = JsFuture::from(promise).await;
            }
        }
    }
}

fn build_wasm_result(
    out_width: usize,
    out_height: usize,
    has_alpha: bool,
    quant: pixelator_core::sampling::QuantizedResult,
    transparent_mask: Option<&[bool]>,
) -> WasmPixelateResult {
    let n_out = out_width * out_height;
    let mut rgba = Vec::with_capacity(n_out * 4);
    for i in 0..n_out {
        if transparent_mask.is_some_and(|m| m[i]) {
            rgba.extend_from_slice(&[0, 0, 0, 0]);
        } else {
            let c = quant.rgb[i];
            rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
        }
    }
    let mut palette_rgb = Vec::new();
    if let Some(pal) = quant.palette {
        palette_rgb.reserve(pal.len() * 3);
        for c in pal {
            palette_rgb.extend_from_slice(&c);
        }
    }
    WasmPixelateResult {
        width: out_width,
        height: out_height,
        rgba,
        palette_rgb,
        indices: quant.indices.unwrap_or_default(),
        has_alpha,
    }
}

fn build_wasm_video_result(out: VideoOutput) -> WasmVideoResult {
    let mut rgba_frames = Vec::with_capacity(out.frames.len() * out.width * out.height * 4);
    for f in &out.frames {
        rgba_frames.extend_from_slice(&f.rgba);
    }
    let mut shared_palette_rgb = Vec::new();
    if let Some(pal) = out.shared_palette {
        shared_palette_rgb.reserve(pal.len() * 3);
        for c in pal {
            shared_palette_rgb.extend_from_slice(&c);
        }
    }
    WasmVideoResult {
        width: out.width,
        height: out.height,
        frame_count: out.frames.len(),
        rgba_frames,
        shared_palette_rgb,
    }
}

#[wasm_bindgen]
pub struct WasmPixelateResult {
    width: usize,
    height: usize,
    rgba: Vec<u8>,
    palette_rgb: Vec<u8>,
    indices: Vec<u8>,
    has_alpha: bool,
}

#[wasm_bindgen]
impl WasmPixelateResult {
    #[wasm_bindgen(getter)]
    pub fn width(&self) -> usize {
        self.width
    }

    #[wasm_bindgen(getter)]
    pub fn height(&self) -> usize {
        self.height
    }

    #[wasm_bindgen(getter)]
    pub fn has_alpha(&self) -> bool {
        self.has_alpha
    }

    #[wasm_bindgen(getter)]
    pub fn rgba(&self) -> Vec<u8> {
        self.rgba.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn palette_rgb(&self) -> Vec<u8> {
        self.palette_rgb.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn indices(&self) -> Vec<u8> {
        self.indices.clone()
    }
}

/// Pixelate an RGBA8 `Uint8ClampedArray` from a browser `<canvas>` / `ImageData`.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn pixelate_image_rgba(
    src_rgba: &[u8],
    in_width: usize,
    in_height: usize,
    out_width: usize,
    out_height: usize,
    palette_size: usize,
    exaggeration: f64,
    chroma_restore: f32,
    smooth: bool,
    denoise: bool,
    repeat_x: bool,
    repeat_y: bool,
    nearest_sample: bool,
    has_alpha: bool,
    seed: u32,
) -> WasmPixelateResult {
    let cfg = PixelateConfig {
        out_width: out_width.max(1),
        out_height: out_height.max(1),
        palette_size,
        exaggeration: exaggeration.max(0.0),
        chroma_restore: chroma_restore.max(0.0),
        smooth,
        denoise,
        repeat_x,
        repeat_y,
        sample_mode: if nearest_sample {
            SampleMode::Nearest
        } else {
            SampleMode::KMeans
        },
        seed: seed as u64,
        ..Default::default()
    };

    let out = pixelate_rgba(src_rgba, in_width, in_height, has_alpha, &cfg);
    let mut palette_rgb = Vec::new();
    if let Some(pal) = out.palette {
        palette_rgb.reserve(pal.len() * 3);
        for c in pal {
            palette_rgb.extend_from_slice(&c);
        }
    }

    WasmPixelateResult {
        width: out.width,
        height: out.height,
        rgba: out.rgba,
        palette_rgb,
        indices: out.indices.unwrap_or_default(),
        has_alpha: out.has_alpha,
    }
}

/// Async WASM CPU pixelation with stage-by-stage progress callback `on_progress(stage, ratio)`.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub async fn pixelate_image_rgba_progress(
    src_rgba: Vec<u8>,
    in_width: usize,
    in_height: usize,
    out_width: usize,
    out_height: usize,
    palette_size: usize,
    exaggeration: f64,
    chroma_restore: f32,
    smooth: bool,
    denoise: bool,
    repeat_x: bool,
    repeat_y: bool,
    nearest_sample: bool,
    has_alpha: bool,
    seed: u32,
    on_progress: Option<js_sys::Function>,
) -> Result<WasmPixelateResult, JsValue> {
    let cfg = PixelateConfig {
        out_width: out_width.max(1),
        out_height: out_height.max(1),
        palette_size,
        exaggeration: exaggeration.max(0.0),
        chroma_restore: chroma_restore.max(0.0),
        smooth,
        denoise,
        repeat_x,
        repeat_y,
        sample_mode: if nearest_sample {
            SampleMode::Nearest
        } else {
            SampleMode::KMeans
        },
        seed: seed as u64,
        ..Default::default()
    };

    report_progress(&on_progress, "Converting sRGB → OKLab...", 0.08).await;
    let n = in_width * in_height;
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

    report_progress(&on_progress, "Computing information map (DoG)...", 0.22).await;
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

    report_progress(&on_progress, "Relaxing sampling grid...", 0.42).await;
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

    report_progress(&on_progress, "Sampling colors (CPU)...", 0.65).await;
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

    report_progress(&on_progress, "Quantizing palette & restoring chroma...", 0.88).await;
    let quant = quantize_palette(
        &raw_oklab,
        cfg.palette_size,
        transparent_mask.as_deref(),
        cfg.chroma_restore,
        cfg.chroma_percentile,
        cfg.seed,
    );

    report_progress(&on_progress, "Done", 1.0).await;
    Ok(build_wasm_result(
        cfg.out_width,
        cfg.out_height,
        has_alpha,
        quant,
        transparent_mask.as_deref(),
    ))
}

/// Reusable WebGPU pixelator instance (initializes device & WGSL shaders once).
#[wasm_bindgen]
pub struct WasmGpuPixelator {
    ctx: pixelator_core::gpu::GpuContext,
}

#[wasm_bindgen]
impl WasmGpuPixelator {
    /// Initialize WebGPU adapter, device, and compute pipelines once.
    pub async fn create() -> Result<WasmGpuPixelator, JsValue> {
        let ctx = pixelator_core::gpu::GpuContext::new()
            .await
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(WasmGpuPixelator { ctx })
    }

    /// Pixelate an RGBA8 image reusing the initialized WebGPU device/pipelines.
    #[allow(clippy::too_many_arguments)]
    pub async fn pixelate_image_rgba(
        &self,
        src_rgba: Vec<u8>,
        in_width: usize,
        in_height: usize,
        out_width: usize,
        out_height: usize,
        palette_size: usize,
        exaggeration: f64,
        chroma_restore: f32,
        smooth: bool,
        denoise: bool,
        repeat_x: bool,
        repeat_y: bool,
        nearest_sample: bool,
        has_alpha: bool,
        seed: u32,
    ) -> Result<WasmPixelateResult, JsValue> {
        let cfg = PixelateConfig {
            out_width: out_width.max(1),
            out_height: out_height.max(1),
            palette_size,
            exaggeration: exaggeration.max(0.0),
            chroma_restore: chroma_restore.max(0.0),
            smooth,
            denoise,
            repeat_x,
            repeat_y,
            sample_mode: if nearest_sample {
                SampleMode::Nearest
            } else {
                SampleMode::KMeans
            },
            seed: seed as u64,
            ..Default::default()
        };

        let out = self
            .ctx
            .pixelate_rgba(&src_rgba, in_width, in_height, has_alpha, &cfg)
            .await
            .map_err(|e| JsValue::from_str(&e))?;

        let mut palette_rgb = Vec::new();
        if let Some(pal) = out.palette {
            palette_rgb.reserve(pal.len() * 3);
            for c in pal {
                palette_rgb.extend_from_slice(&c);
            }
        }

        Ok(WasmPixelateResult {
            width: out.width,
            height: out.height,
            rgba: out.rgba,
            palette_rgb,
            indices: out.indices.unwrap_or_default(),
            has_alpha: out.has_alpha,
        })
    }

    /// WebGPU pixelation with stage-by-stage progress callback `on_progress(stage, ratio)`.
    #[allow(clippy::too_many_arguments)]
    pub async fn pixelate_image_rgba_progress(
        &self,
        src_rgba: Vec<u8>,
        in_width: usize,
        in_height: usize,
        out_width: usize,
        out_height: usize,
        palette_size: usize,
        exaggeration: f64,
        chroma_restore: f32,
        smooth: bool,
        denoise: bool,
        repeat_x: bool,
        repeat_y: bool,
        nearest_sample: bool,
        has_alpha: bool,
        seed: u32,
        on_progress: Option<js_sys::Function>,
    ) -> Result<WasmPixelateResult, JsValue> {
        let cfg = PixelateConfig {
            out_width: out_width.max(1),
            out_height: out_height.max(1),
            palette_size,
            exaggeration: exaggeration.max(0.0),
            chroma_restore: chroma_restore.max(0.0),
            smooth,
            denoise,
            repeat_x,
            repeat_y,
            sample_mode: if nearest_sample {
                SampleMode::Nearest
            } else {
                SampleMode::KMeans
            },
            seed: seed as u64,
            ..Default::default()
        };

        report_progress(&on_progress, "Computing OKLab & info map (WebGPU)...", 0.15).await;
        let (oklab_buf, info_map) = self
            .ctx
            .compute_info_on_gpu(&src_rgba, in_width, in_height, has_alpha, &cfg)
            .await
            .map_err(|e| JsValue::from_str(&e))?;

        report_progress(&on_progress, "Relaxing sampling grid...", 0.45).await;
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

        report_progress(&on_progress, "Sampling colors (WebGPU)...", 0.70).await;
        let (raw_oklab, transparent_mask) = self
            .ctx
            .sample_from_oklab_buf(
                &oklab_buf,
                in_width,
                in_height,
                has_alpha,
                &grid,
                &cfg,
                cfg.seed as u32,
            )
            .await
            .map_err(|e| JsValue::from_str(&e))?;

        report_progress(&on_progress, "Quantizing palette & restoring chroma...", 0.90).await;
        let quant = quantize_palette(
            &raw_oklab,
            cfg.palette_size,
            transparent_mask.as_deref(),
            cfg.chroma_restore,
            cfg.chroma_percentile,
            cfg.seed,
        );

        report_progress(&on_progress, "Done", 1.0).await;
        Ok(build_wasm_result(
            cfg.out_width,
            cfg.out_height,
            has_alpha,
            quant,
            transparent_mask.as_deref(),
        ))
    }

    /// Pixelate concatenated RGBA8 video frames reusing the initialized WebGPU device/pipelines.
    #[allow(clippy::too_many_arguments)]
    pub async fn pixelate_video_rgba(
        &self,
        src_frames_rgba: Vec<u8>,
        frame_count: usize,
        in_width: usize,
        in_height: usize,
        out_width: usize,
        out_height: usize,
        palette_size: usize,
        per_frame_palette: bool,
        exaggeration: f64,
        chroma_restore: f32,
        smooth: bool,
        denoise: bool,
        repeat_x: bool,
        repeat_y: bool,
        repeat_t: bool,
        nearest_sample: bool,
        seed: u32,
    ) -> Result<WasmVideoResult, JsValue> {
        let frame_bytes = in_width * in_height * 4;
        let slices: Vec<&[u8]> = (0..frame_count)
            .filter_map(|t| src_frames_rgba.get(t * frame_bytes..(t + 1) * frame_bytes))
            .collect();

        let cfg = VideoConfig {
            base: PixelateConfig {
                out_width: out_width.max(1),
                out_height: out_height.max(1),
                palette_size,
                max_iters: 30,
                exaggeration: exaggeration.max(0.0),
                chroma_restore: chroma_restore.max(0.0),
                smooth,
                denoise,
                repeat_x,
                repeat_y,
                sample_mode: if nearest_sample {
                    SampleMode::Nearest
                } else {
                    SampleMode::KMeans
                },
                seed: seed as u64,
                ..Default::default()
            },
            palette_mode: if per_frame_palette {
                PaletteMode::PerFrame
            } else {
                PaletteMode::Shared
            },
            repeat_t,
            temporal_smooth_passes: if smooth { 2 } else { 0 },
        };

        let out = self
            .ctx
            .pixelate_video_frames(&slices, in_width, in_height, false, &cfg)
            .await
            .map_err(|e| JsValue::from_str(&e))?;

        Ok(build_wasm_video_result(out))
    }

    /// WebGPU video pixelation with per-frame progress callback `on_progress(stage, ratio)`.
    #[allow(clippy::too_many_arguments)]
    pub async fn pixelate_video_rgba_progress(
        &self,
        src_frames_rgba: Vec<u8>,
        frame_count: usize,
        in_width: usize,
        in_height: usize,
        out_width: usize,
        out_height: usize,
        palette_size: usize,
        per_frame_palette: bool,
        exaggeration: f64,
        chroma_restore: f32,
        smooth: bool,
        denoise: bool,
        repeat_x: bool,
        repeat_y: bool,
        repeat_t: bool,
        nearest_sample: bool,
        seed: u32,
        on_progress: Option<js_sys::Function>,
    ) -> Result<WasmVideoResult, JsValue> {
        let frame_bytes = in_width * in_height * 4;
        let slices: Vec<&[u8]> = (0..frame_count)
            .filter_map(|t| src_frames_rgba.get(t * frame_bytes..(t + 1) * frame_bytes))
            .collect();
        let t_len = slices.len();

        let cfg = VideoConfig {
            base: PixelateConfig {
                out_width: out_width.max(1),
                out_height: out_height.max(1),
                palette_size,
                max_iters: 30,
                exaggeration: exaggeration.max(0.0),
                chroma_restore: chroma_restore.max(0.0),
                smooth,
                denoise,
                repeat_x,
                repeat_y,
                sample_mode: if nearest_sample {
                    SampleMode::Nearest
                } else {
                    SampleMode::KMeans
                },
                seed: seed as u64,
                ..Default::default()
            },
            palette_mode: if per_frame_palette {
                PaletteMode::PerFrame
            } else {
                PaletteMode::Shared
            },
            repeat_t,
            temporal_smooth_passes: if smooth { 2 } else { 0 },
        };

        if t_len == 0 {
            return Ok(build_wasm_video_result(VideoOutput {
                width: cfg.base.out_width,
                height: cfg.base.out_height,
                has_alpha: false,
                shared_palette: None,
                frames: vec![],
            }));
        }

        let base = &cfg.base;
        let mut grids = Vec::with_capacity(t_len);
        for (t, src) in slices.iter().enumerate() {
            if t % 2 == 0 || t + 1 == t_len {
                let ratio = 0.05 + 0.40 * ((t + 1) as f64 / t_len as f64);
                report_progress(
                    &on_progress,
                    &format!("Info & grid (WebGPU): {}/{}", t + 1, t_len),
                    ratio,
                )
                .await;
            }
            let (_oklab_buf, info_map) = self
                .ctx
                .compute_info_on_gpu(src, in_width, in_height, false, base)
                .await
                .map_err(|e| JsValue::from_str(&e))?;
            let grid = relax_sampling_grid(
                &info_map,
                in_width,
                in_height,
                base.out_width,
                base.out_height,
                base.max_iters,
                base.strength,
                if base.smooth { base.smoothness } else { 0.0 },
                base.exaggeration,
                base.repeat_x,
                base.repeat_y,
            );
            grids.push(grid);
        }

        if base.smooth && cfg.temporal_smooth_passes > 0 {
            report_progress(&on_progress, "Temporal grid smoothing...", 0.48).await;
            smooth_grids_temporally(
                &mut grids,
                in_width,
                in_height,
                base.smoothness,
                cfg.temporal_smooth_passes,
                base.repeat_x,
                base.repeat_y,
                cfg.repeat_t,
            );
        }

        let mut sampled_frames = Vec::with_capacity(t_len);
        for (t, src) in slices.iter().enumerate() {
            if t % 2 == 0 || t + 1 == t_len {
                let ratio = 0.50 + 0.38 * ((t + 1) as f64 / t_len as f64);
                report_progress(
                    &on_progress,
                    &format!("Sampling colors (WebGPU): {}/{}", t + 1, t_len),
                    ratio,
                )
                .await;
            }
            let seed_t = (base.seed as u32).wrapping_add((t as u32).wrapping_mul(0x517C_C1B7));
            let res = self
                .ctx
                .sample_frame_on_gpu(src, in_width, in_height, false, &grids[t], base, seed_t)
                .await
                .map_err(|e| JsValue::from_str(&e))?;
            sampled_frames.push(res);
        }

        report_progress(&on_progress, "Quantizing palette & restoring chroma...", 0.92).await;
        let out = quantize_sampled_video_frames(
            sampled_frames,
            base.out_width,
            base.out_height,
            false,
            &cfg,
        );
        report_progress(&on_progress, "Done", 1.0).await;
        Ok(build_wasm_video_result(out))
    }
}

/// Convenience one-shot WebGPU pixelation (creates a new GPU context per call).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub async fn pixelate_image_rgba_gpu(
    src_rgba: Vec<u8>,
    in_width: usize,
    in_height: usize,
    out_width: usize,
    out_height: usize,
    palette_size: usize,
    exaggeration: f64,
    chroma_restore: f32,
    smooth: bool,
    denoise: bool,
    repeat_x: bool,
    repeat_y: bool,
    nearest_sample: bool,
    has_alpha: bool,
    seed: u32,
) -> Result<WasmPixelateResult, JsValue> {
    let gpu = WasmGpuPixelator::create().await?;
    gpu.pixelate_image_rgba(
        src_rgba,
        in_width,
        in_height,
        out_width,
        out_height,
        palette_size,
        exaggeration,
        chroma_restore,
        smooth,
        denoise,
        repeat_x,
        repeat_y,
        nearest_sample,
        has_alpha,
        seed,
    )
    .await
}

#[wasm_bindgen]
pub struct WasmVideoResult {
    width: usize,
    height: usize,
    frame_count: usize,
    rgba_frames: Vec<u8>,
    shared_palette_rgb: Vec<u8>,
}

#[wasm_bindgen]
impl WasmVideoResult {
    #[wasm_bindgen(getter)]
    pub fn width(&self) -> usize {
        self.width
    }

    #[wasm_bindgen(getter)]
    pub fn height(&self) -> usize {
        self.height
    }

    #[wasm_bindgen(getter)]
    pub fn frame_count(&self) -> usize {
        self.frame_count
    }

    /// Concatenated RGBA8 frames (`frame_count * width * height * 4` bytes).
    #[wasm_bindgen(getter)]
    pub fn rgba_frames(&self) -> Vec<u8> {
        self.rgba_frames.clone()
    }

    /// Flat RGB palette when shared palette mode is used.
    #[wasm_bindgen(getter)]
    pub fn shared_palette_rgb(&self) -> Vec<u8> {
        self.shared_palette_rgb.clone()
    }
}

/// Pixelate concatenated RGBA8 video frames (`frame_count * in_width * in_height * 4`).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn pixelate_video_rgba(
    src_frames_rgba: &[u8],
    frame_count: usize,
    in_width: usize,
    in_height: usize,
    out_width: usize,
    out_height: usize,
    palette_size: usize,
    per_frame_palette: bool,
    exaggeration: f64,
    chroma_restore: f32,
    smooth: bool,
    denoise: bool,
    repeat_x: bool,
    repeat_y: bool,
    repeat_t: bool,
    nearest_sample: bool,
    seed: u32,
) -> WasmVideoResult {
    let frame_bytes = in_width * in_height * 4;
    let slices: Vec<&[u8]> = (0..frame_count)
        .filter_map(|t| src_frames_rgba.get(t * frame_bytes..(t + 1) * frame_bytes))
        .collect();

    let cfg = VideoConfig {
        base: PixelateConfig {
            out_width: out_width.max(1),
            out_height: out_height.max(1),
            palette_size,
            max_iters: 30,
            exaggeration: exaggeration.max(0.0),
            chroma_restore: chroma_restore.max(0.0),
            smooth,
            denoise,
            repeat_x,
            repeat_y,
            sample_mode: if nearest_sample {
                SampleMode::Nearest
            } else {
                SampleMode::KMeans
            },
            seed: seed as u64,
            ..Default::default()
        },
        palette_mode: if per_frame_palette {
            PaletteMode::PerFrame
        } else {
            PaletteMode::Shared
        },
        repeat_t,
        temporal_smooth_passes: if smooth { 2 } else { 0 },
    };

    let out = pixelate_video_frames(&slices, in_width, in_height, false, &cfg);
    build_wasm_video_result(out)
}

/// Async WASM CPU video pixelation with per-frame progress callback `on_progress(stage, ratio)`.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub async fn pixelate_video_rgba_progress(
    src_frames_rgba: Vec<u8>,
    frame_count: usize,
    in_width: usize,
    in_height: usize,
    out_width: usize,
    out_height: usize,
    palette_size: usize,
    per_frame_palette: bool,
    exaggeration: f64,
    chroma_restore: f32,
    smooth: bool,
    denoise: bool,
    repeat_x: bool,
    repeat_y: bool,
    repeat_t: bool,
    nearest_sample: bool,
    seed: u32,
    on_progress: Option<js_sys::Function>,
) -> Result<WasmVideoResult, JsValue> {
    let frame_bytes = in_width * in_height * 4;
    let slices: Vec<&[u8]> = (0..frame_count)
        .filter_map(|t| src_frames_rgba.get(t * frame_bytes..(t + 1) * frame_bytes))
        .collect();
    let t_len = slices.len();

    let cfg = VideoConfig {
        base: PixelateConfig {
            out_width: out_width.max(1),
            out_height: out_height.max(1),
            palette_size,
            max_iters: 30,
            exaggeration: exaggeration.max(0.0),
            chroma_restore: chroma_restore.max(0.0),
            smooth,
            denoise,
            repeat_x,
            repeat_y,
            sample_mode: if nearest_sample {
                SampleMode::Nearest
            } else {
                SampleMode::KMeans
            },
            seed: seed as u64,
            ..Default::default()
        },
        palette_mode: if per_frame_palette {
            PaletteMode::PerFrame
        } else {
            PaletteMode::Shared
        },
        repeat_t,
        temporal_smooth_passes: if smooth { 2 } else { 0 },
    };

    if t_len == 0 {
        return Ok(build_wasm_video_result(VideoOutput {
            width: cfg.base.out_width,
            height: cfg.base.out_height,
            has_alpha: false,
            shared_palette: None,
            frames: vec![],
        }));
    }

    let base = &cfg.base;
    let n_in = in_width * in_height;
    let mut oklabs = Vec::with_capacity(t_len);
    let mut grids = Vec::with_capacity(t_len);
    const INV_255: f32 = 1.0 / 255.0;

    for (t, src) in slices.iter().enumerate() {
        if t % 2 == 0 || t + 1 == t_len {
            let ratio = 0.05 + 0.40 * ((t + 1) as f64 / t_len as f64);
            report_progress(
                &on_progress,
                &format!("Info & grid (CPU): {}/{}", t + 1, t_len),
                ratio,
            )
            .await;
        }
        let mut oklab = Vec::with_capacity(n_in);
        for chunk in src.chunks_exact(4) {
            oklab.push(srgb_to_oklab([
                chunk[0] as f32 * INV_255,
                chunk[1] as f32 * INV_255,
                chunk[2] as f32 * INV_255,
            ]));
        }
        let info_map = compute_information_map(
            &oklab,
            None,
            in_width,
            in_height,
            if base.denoise { base.denoise_radius } else { 0 },
            base.exaggeration as f32,
            base.repeat_x,
            base.repeat_y,
        );
        let grid = relax_sampling_grid(
            &info_map,
            in_width,
            in_height,
            base.out_width,
            base.out_height,
            base.max_iters,
            base.strength,
            if base.smooth { base.smoothness } else { 0.0 },
            base.exaggeration,
            base.repeat_x,
            base.repeat_y,
        );
        oklabs.push(oklab);
        grids.push(grid);
    }

    if base.smooth && cfg.temporal_smooth_passes > 0 {
        report_progress(&on_progress, "Temporal grid smoothing...", 0.48).await;
        smooth_grids_temporally(
            &mut grids,
            in_width,
            in_height,
            base.smoothness,
            cfg.temporal_smooth_passes,
            base.repeat_x,
            base.repeat_y,
            cfg.repeat_t,
        );
    }

    let mut sampled_frames = Vec::with_capacity(t_len);
    for t in 0..t_len {
        if t % 2 == 0 || t + 1 == t_len {
            let ratio = 0.50 + 0.38 * ((t + 1) as f64 / t_len as f64);
            report_progress(
                &on_progress,
                &format!("Sampling colors (CPU): {}/{}", t + 1, t_len),
                ratio,
            )
            .await;
        }
        let res = sample_colors(
            &oklabs[t],
            None,
            in_width,
            in_height,
            &grids[t],
            base.sample_mode,
            base.max_k,
            base.alpha_threshold,
            base.repeat_x,
            base.repeat_y,
            base.seed.wrapping_add((t as u64).wrapping_mul(0x517C_C1B7)),
        );
        sampled_frames.push(res);
    }

    report_progress(&on_progress, "Quantizing palette & restoring chroma...", 0.92).await;
    let out = quantize_sampled_video_frames(
        sampled_frames,
        base.out_width,
        base.out_height,
        false,
        &cfg,
    );
    report_progress(&on_progress, "Done", 1.0).await;
    Ok(build_wasm_video_result(out))
}
