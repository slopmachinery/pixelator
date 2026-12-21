//! PyO3 native Python extension (`import pixelator_rs`) wrapping `pixelator-core`
//! (both Rayon multi-threaded CPU and reusable `wgpu` GPU).

use pixelator_core::gpu::GpuContext;
use pixelator_core::sampling::SampleMode;
use pixelator_core::video::{pixelate_video_frames as core_pixelate_video, PaletteMode, VideoConfig, VideoOutput};
use pixelator_core::{pixelate_rgba as core_pixelate_rgba, PixelateConfig, PixelateOutput};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

fn output_to_pydict<'py>(py: Python<'py>, out: PixelateOutput) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("width", out.width)?;
    dict.set_item("height", out.height)?;
    dict.set_item("has_alpha", out.has_alpha)?;
    dict.set_item("rgba", PyBytes::new(py, &out.rgba))?;
    if let Some(pal) = out.palette {
        let mut flat = Vec::with_capacity(pal.len() * 3);
        for c in pal {
            flat.extend_from_slice(&c);
        }
        dict.set_item("palette_rgb", PyBytes::new(py, &flat))?;
    } else {
        dict.set_item("palette_rgb", py.None())?;
    }
    if let Some(idx) = out.indices {
        dict.set_item("indices", PyBytes::new(py, &idx))?;
    } else {
        dict.set_item("indices", py.None())?;
    }
    Ok(dict)
}

fn video_output_to_pydict<'py>(py: Python<'py>, out: VideoOutput) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("width", out.width)?;
    dict.set_item("height", out.height)?;
    dict.set_item("has_alpha", out.has_alpha)?;

    let frames_list = PyList::empty(py);
    for f in &out.frames {
        frames_list.append(PyBytes::new(py, &f.rgba))?;
    }
    dict.set_item("frames", frames_list)?;

    if let Some(pal) = out.shared_palette {
        let mut flat = Vec::with_capacity(pal.len() * 3);
        for c in pal {
            flat.extend_from_slice(&c);
        }
        dict.set_item("shared_palette_rgb", PyBytes::new(py, &flat))?;
    } else {
        dict.set_item("shared_palette_rgb", py.None())?;
    }
    Ok(dict)
}

#[allow(clippy::too_many_arguments)]
fn make_config(
    out_width: usize,
    out_height: usize,
    colors: usize,
    exaggeration: f64,
    chroma_restore: f32,
    smooth: bool,
    smoothness: f64,
    denoise: bool,
    denoise_radius: usize,
    repeat_x: bool,
    repeat_y: bool,
    nearest: bool,
    alpha_threshold: f32,
    iters: usize,
    strength: f64,
    max_k: usize,
    seed: u64,
) -> PixelateConfig {
    PixelateConfig {
        out_width: out_width.max(1),
        out_height: out_height.max(1),
        palette_size: colors,
        max_iters: iters,
        strength,
        exaggeration: exaggeration.max(0.0),
        smooth,
        smoothness,
        denoise,
        denoise_radius,
        sample_mode: if nearest {
            SampleMode::Nearest
        } else {
            SampleMode::KMeans
        },
        repeat_x,
        repeat_y,
        max_k,
        chroma_restore: chroma_restore.max(0.0),
        chroma_percentile: 75.0,
        alpha_threshold,
        seed,
    }
}

/// Pixelate an RGBA8 bytes buffer on CPU (Rayon multi-threaded).
#[pyfunction]
#[pyo3(signature = (
    src_rgba,
    in_width,
    in_height,
    out_width,
    out_height,
    *,
    colors = 16,
    exaggeration = 1.0,
    chroma_restore = 1.0,
    smooth = true,
    smoothness = 0.15,
    denoise = true,
    denoise_radius = 1,
    repeat_x = false,
    repeat_y = false,
    nearest = false,
    has_alpha = false,
    alpha_threshold = 0.5,
    iters = 40,
    strength = 0.35,
    max_k = 6,
    seed = 42,
))]
#[allow(clippy::too_many_arguments)]
fn pixelate_rgba<'py>(
    py: Python<'py>,
    src_rgba: &[u8],
    in_width: usize,
    in_height: usize,
    out_width: usize,
    out_height: usize,
    colors: usize,
    exaggeration: f64,
    chroma_restore: f32,
    smooth: bool,
    smoothness: f64,
    denoise: bool,
    denoise_radius: usize,
    repeat_x: bool,
    repeat_y: bool,
    nearest: bool,
    has_alpha: bool,
    alpha_threshold: f32,
    iters: usize,
    strength: f64,
    max_k: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let expected = in_width * in_height * 4;
    if src_rgba.len() != expected {
        return Err(PyRuntimeError::new_err(format!(
            "src_rgba length mismatch: {} != {}",
            src_rgba.len(),
            expected
        )));
    }
    let cfg = make_config(
        out_width,
        out_height,
        colors,
        exaggeration,
        chroma_restore,
        smooth,
        smoothness,
        denoise,
        denoise_radius,
        repeat_x,
        repeat_y,
        nearest,
        alpha_threshold,
        iters,
        strength,
        max_k,
        seed,
    );
    let out = py.allow_threads(|| core_pixelate_rgba(src_rgba, in_width, in_height, has_alpha, &cfg));
    output_to_pydict(py, out)
}

/// Pixelate a list of RGBA8 frames on CPU (Rayon multi-threaded).
#[pyfunction]
#[pyo3(signature = (
    frames,
    in_width,
    in_height,
    out_width,
    out_height,
    *,
    colors = 16,
    per_frame_palette = false,
    exaggeration = 1.0,
    chroma_restore = 1.0,
    smooth = true,
    smoothness = 0.15,
    denoise = true,
    denoise_radius = 1,
    repeat_x = false,
    repeat_y = false,
    repeat_t = false,
    nearest = false,
    has_alpha = false,
    alpha_threshold = 0.5,
    iters = 30,
    strength = 0.35,
    max_k = 6,
    seed = 42,
))]
#[allow(clippy::too_many_arguments)]
fn pixelate_video_frames<'py>(
    py: Python<'py>,
    frames: Vec<Vec<u8>>,
    in_width: usize,
    in_height: usize,
    out_width: usize,
    out_height: usize,
    colors: usize,
    per_frame_palette: bool,
    exaggeration: f64,
    chroma_restore: f32,
    smooth: bool,
    smoothness: f64,
    denoise: bool,
    denoise_radius: usize,
    repeat_x: bool,
    repeat_y: bool,
    repeat_t: bool,
    nearest: bool,
    has_alpha: bool,
    alpha_threshold: f32,
    iters: usize,
    strength: f64,
    max_k: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let expected = in_width * in_height * 4;
    for (idx, f) in frames.iter().enumerate() {
        if f.len() != expected {
            return Err(PyRuntimeError::new_err(format!(
                "frame[{idx}] length mismatch: {} != {}",
                f.len(),
                expected
            )));
        }
    }
    let cfg = VideoConfig {
        base: make_config(
            out_width,
            out_height,
            colors,
            exaggeration,
            chroma_restore,
            smooth,
            smoothness,
            denoise,
            denoise_radius,
            repeat_x,
            repeat_y,
            nearest,
            alpha_threshold,
            iters,
            strength,
            max_k,
            seed,
        ),
        palette_mode: if per_frame_palette {
            PaletteMode::PerFrame
        } else {
            PaletteMode::Shared
        },
        repeat_t,
        temporal_smooth_passes: if smooth { 2 } else { 0 },
    };
    let out = py.allow_threads(|| {
        let slices: Vec<&[u8]> = frames.iter().map(|v| v.as_slice()).collect();
        core_pixelate_video(&slices, in_width, in_height, has_alpha, &cfg)
    });
    video_output_to_pydict(py, out)
}

/// Reusable wgpu GPU pixelator for zero-overhead repeated calls from Python.
#[pyclass]
struct GpuPixelator {
    ctx: GpuContext,
}

#[pymethods]
impl GpuPixelator {
    #[new]
    fn new() -> PyResult<Self> {
        let ctx = pollster::block_on(GpuContext::new()).map_err(PyRuntimeError::new_err)?;
        Ok(Self { ctx })
    }

    #[pyo3(signature = (
        src_rgba,
        in_width,
        in_height,
        out_width,
        out_height,
        *,
        colors = 16,
        exaggeration = 1.0,
        chroma_restore = 1.0,
        smooth = true,
        smoothness = 0.15,
        denoise = true,
        denoise_radius = 1,
        repeat_x = false,
        repeat_y = false,
        nearest = false,
        has_alpha = false,
        alpha_threshold = 0.5,
        iters = 40,
        strength = 0.35,
        max_k = 6,
        seed = 42,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn pixelate_rgba<'py>(
        &self,
        py: Python<'py>,
        src_rgba: &[u8],
        in_width: usize,
        in_height: usize,
        out_width: usize,
        out_height: usize,
        colors: usize,
        exaggeration: f64,
        chroma_restore: f32,
        smooth: bool,
        smoothness: f64,
        denoise: bool,
        denoise_radius: usize,
        repeat_x: bool,
        repeat_y: bool,
        nearest: bool,
        has_alpha: bool,
        alpha_threshold: f32,
        iters: usize,
        strength: f64,
        max_k: usize,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let expected = in_width * in_height * 4;
        if src_rgba.len() != expected {
            return Err(PyRuntimeError::new_err(format!(
                "src_rgba length mismatch: {} != {}",
                src_rgba.len(),
                expected
            )));
        }
        let cfg = make_config(
            out_width,
            out_height,
            colors,
            exaggeration,
            chroma_restore,
            smooth,
            smoothness,
            denoise,
            denoise_radius,
            repeat_x,
            repeat_y,
            nearest,
            alpha_threshold,
            iters,
            strength,
            max_k,
            seed,
        );
        let out = py
            .allow_threads(|| {
                pollster::block_on(
                    self.ctx
                        .pixelate_rgba(src_rgba, in_width, in_height, has_alpha, &cfg),
                )
            })
            .map_err(PyRuntimeError::new_err)?;
        output_to_pydict(py, out)
    }

    #[pyo3(signature = (
        frames,
        in_width,
        in_height,
        out_width,
        out_height,
        *,
        colors = 16,
        per_frame_palette = false,
        exaggeration = 1.0,
        chroma_restore = 1.0,
        smooth = true,
        smoothness = 0.15,
        denoise = true,
        denoise_radius = 1,
        repeat_x = false,
        repeat_y = false,
        repeat_t = false,
        nearest = false,
        has_alpha = false,
        alpha_threshold = 0.5,
        iters = 30,
        strength = 0.35,
        max_k = 6,
        seed = 42,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn pixelate_video_frames<'py>(
        &self,
        py: Python<'py>,
        frames: Vec<Vec<u8>>,
        in_width: usize,
        in_height: usize,
        out_width: usize,
        out_height: usize,
        colors: usize,
        per_frame_palette: bool,
        exaggeration: f64,
        chroma_restore: f32,
        smooth: bool,
        smoothness: f64,
        denoise: bool,
        denoise_radius: usize,
        repeat_x: bool,
        repeat_y: bool,
        repeat_t: bool,
        nearest: bool,
        has_alpha: bool,
        alpha_threshold: f32,
        iters: usize,
        strength: f64,
        max_k: usize,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let expected = in_width * in_height * 4;
        for (idx, f) in frames.iter().enumerate() {
            if f.len() != expected {
                return Err(PyRuntimeError::new_err(format!(
                    "frame[{idx}] length mismatch: {} != {}",
                    f.len(),
                    expected
                )));
            }
        }
        let cfg = VideoConfig {
            base: make_config(
                out_width,
                out_height,
                colors,
                exaggeration,
                chroma_restore,
                smooth,
                smoothness,
                denoise,
                denoise_radius,
                repeat_x,
                repeat_y,
                nearest,
                alpha_threshold,
                iters,
                strength,
                max_k,
                seed,
            ),
            palette_mode: if per_frame_palette {
                PaletteMode::PerFrame
            } else {
                PaletteMode::Shared
            },
            repeat_t,
            temporal_smooth_passes: if smooth { 2 } else { 0 },
        };
        let out = py
            .allow_threads(|| {
                let slices: Vec<&[u8]> = frames.iter().map(|v| v.as_slice()).collect();
                pollster::block_on(
                    self.ctx
                        .pixelate_video_frames(&slices, in_width, in_height, has_alpha, &cfg),
                )
            })
            .map_err(PyRuntimeError::new_err)?;
        video_output_to_pydict(py, out)
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pixelate_rgba, m)?)?;
    m.add_function(wrap_pyfunction!(pixelate_video_frames, m)?)?;
    m.add_class::<GpuPixelator>()?;
    Ok(())
}
