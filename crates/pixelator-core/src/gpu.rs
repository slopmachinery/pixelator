//! wgpu (WGSL) GPU-accelerated backend for native (DX12/Vulkan/Metal) and WebGPU (WASM).
//!
//! Runs the heavy per-pixel / per-cell stages on the GPU:
//!   1. sRGB -> OKLab + alpha-weighted feature map
//!   2. Multi-scale Laplacian (DoG) + local variance information map
//!   3. Distance-weighted k-means++ / nearest color sampling per cell
//! Grid relaxation and final palette quantization stay on CPU (~1-5ms).

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::grid::{compute_dual_bounds, relax_sampling_grid, smooth_grids_temporally, SamplingGrid};
use crate::sampling::{quantize_palette, SampleMode};
use crate::video::{quantize_sampled_video_frames, VideoConfig, VideoOutput};
use crate::{PixelateConfig, PixelateOutput};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InfoParams {
    width: u32,
    height: u32,
    radius: u32,
    has_alpha: u32,
    repeat_x: u32,
    repeat_y: u32,
    exaggeration: f32,
    scale_weight: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SampleParams {
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    mode: u32,
    max_k: u32,
    has_alpha: u32,
    repeat_x: u32,
    repeat_y: u32,
    seed: u32,
    alpha_threshold: f32,
    mean_info: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CellMeta {
    cx: f32,
    cy: f32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    cell_info: f32,
    _pad: f32,
}

pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    oklab_pipeline: wgpu::ComputePipeline,
    blur_h_pipeline: wgpu::ComputePipeline,
    blur_v_pipeline: wgpu::ComputePipeline,
    square_pipeline: wgpu::ComputePipeline,
    lap_pipeline: wgpu::ComputePipeline,
    entropy_pipeline: wgpu::ComputePipeline,
    sample_pipeline: wgpu::ComputePipeline,
}

impl GpuContext {
    /// Initialize a wgpu device and compile all WGSL compute pipelines.
    /// Works identically on native (DX12/Vulkan/Metal) and browser WebGPU (WASM).
    pub async fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| "No compatible GPU / WebGPU adapter found".to_string())?;

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("pixelator-wgpu-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::downlevel_defaults()
                        .using_resolution(adapter.limits()),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| format!("Failed to request GPU device: {e}"))?;

        let oklab_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("oklab.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/oklab.wgsl").into()),
        });
        let blur_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blur.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/blur.wgsl").into()),
        });
        let reduce_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("reduce.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/reduce.wgsl").into()),
        });
        let sample_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sample.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/sample.wgsl").into()),
        });

        let mk_pipe = |module: &wgpu::ShaderModule, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        Ok(Self {
            oklab_pipeline: mk_pipe(&oklab_mod, "srgb_to_oklab_pass"),
            blur_h_pipeline: mk_pipe(&blur_mod, "box_blur_h"),
            blur_v_pipeline: mk_pipe(&blur_mod, "box_blur_v"),
            square_pipeline: mk_pipe(&blur_mod, "square_feat"),
            lap_pipeline: mk_pipe(&reduce_mod, "accum_laplacian"),
            entropy_pipeline: mk_pipe(&reduce_mod, "compute_entropy"),
            sample_pipeline: mk_pipe(&sample_mod, "sample_colors_pass"),
            device,
            queue,
        })
    }

    fn dispatch_blur_2d(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        in_buf: &wgpu::Buffer,
        tmp_buf: &wgpu::Buffer,
        out_buf: &wgpu::Buffer,
        params: InfoParams,
        wg_x: u32,
        wg_y: u32,
    ) {
        let param_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("blur_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let bg_h = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blur_h_bg"),
            layout: &self.blur_h_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: in_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: tmp_buf.as_entire_binding(),
                },
            ],
        });
        let bg_v = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blur_v_bg"),
            layout: &self.blur_v_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: tmp_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.blur_h_pipeline);
        pass.set_bind_group(0, &bg_h, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);

        pass.set_pipeline(&self.blur_v_pipeline);
        pass.set_bind_group(0, &bg_v, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }

    async fn read_f32_buffer(&self, src: &wgpu::Buffer, count: usize) -> Result<Vec<f32>, String> {
        let byte_len = (count * std::mem::size_of::<f32>()) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging_read"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = futures_channel::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });

        #[cfg(not(target_arch = "wasm32"))]
        self.device.poll(wgpu::Maintain::Wait);

        rx.await
            .map_err(|_| "GPU map channel canceled".to_string())?
            .map_err(|e| format!("GPU buffer map failed: {e}"))?;

        let data = slice.get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        Ok(out)
    }

    /// Run GPU-accelerated 2D pixelation on an RGBA8 image.
    pub async fn pixelate_rgba(
        &self,
        src_rgba: &[u8],
        in_width: usize,
        in_height: usize,
        has_alpha: bool,
        cfg: &PixelateConfig,
    ) -> Result<PixelateOutput, String> {
        let n = in_width * in_height;
        assert_eq!(src_rgba.len(), n * 4, "src_rgba length mismatch");

        let wg_x = (in_width as u32).div_ceil(16);
        let wg_y = (in_height as u32).div_ceil(16);
        let vec4_bytes = (n * 16) as u64;
        let f32_bytes = (n * 4) as u64;

        let src_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("src_rgba"),
                contents: src_rgba,
                usage: wgpu::BufferUsages::STORAGE,
            });
        let oklab_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("oklab"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let feat_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("feat"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let smooth_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tmp_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tmp"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let blurred_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("blurred"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let mean_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mean_local"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let sq_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth_sq"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let mean_sq_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mean_sq"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let lap_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lap_acc"),
                contents: bytemuck::cast_slice(&vec![0.0f32; n]),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        let ent_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("entropy"),
            size: f32_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let base_params = InfoParams {
            width: in_width as u32,
            height: in_height as u32,
            radius: 0,
            has_alpha: u32::from(has_alpha),
            repeat_x: u32::from(cfg.repeat_x),
            repeat_y: u32::from(cfg.repeat_y),
            exaggeration: cfg.exaggeration as f32,
            scale_weight: 1.0 / 3.0,
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());

        // 1. sRGB -> OKLab + feature buffer
        let oklab_param_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("oklab_params"),
                contents: bytemuck::bytes_of(&base_params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let oklab_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("oklab_bg"),
            layout: &self.oklab_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: oklab_param_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: oklab_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: feat_buf.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.oklab_pipeline);
            pass.set_bind_group(0, &oklab_bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // 2. Optional denoise blur -> smooth_buf
        if cfg.denoise && cfg.denoise_radius > 0 {
            let mut p = base_params;
            p.radius = cfg.denoise_radius as u32;
            self.dispatch_blur_2d(&mut encoder, &feat_buf, &tmp_buf, &smooth_buf, p, wg_x, wg_y);
        } else {
            encoder.copy_buffer_to_buffer(&feat_buf, 0, &smooth_buf, 0, vec4_bytes);
        }

        // 3. Local variance (mean_local, mean_sq -> entropy)
        {
            let mut p_var = base_params;
            p_var.radius = 2;
            self.dispatch_blur_2d(&mut encoder, &smooth_buf, &tmp_buf, &mean_buf, p_var, wg_x, wg_y);

            let sq_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sq_bg"),
                layout: &self.square_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: oklab_param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: smooth_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: sq_buf.as_entire_binding(),
                    },
                ],
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.square_pipeline);
                pass.set_bind_group(0, &sq_bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }

            self.dispatch_blur_2d(&mut encoder, &sq_buf, &tmp_buf, &mean_sq_buf, p_var, wg_x, wg_y);

            let ent_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ent_bg"),
                layout: &self.entropy_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: oklab_param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: mean_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: mean_sq_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: ent_buf.as_entire_binding(),
                    },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.entropy_pipeline);
            pass.set_bind_group(0, &ent_bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // 4. Multi-scale Laplacian (radii 1, 2, 4) -> lap_buf
        for r in [1u32, 2, 4] {
            let mut p_lap = base_params;
            p_lap.radius = r;
            self.dispatch_blur_2d(
                &mut encoder,
                &smooth_buf,
                &tmp_buf,
                &blurred_buf,
                p_lap,
                wg_x,
                wg_y,
            );
            let lap_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lap_bg"),
                layout: &self.lap_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: oklab_param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: smooth_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: blurred_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: lap_buf.as_entire_binding(),
                    },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.lap_pipeline);
            pass.set_bind_group(0, &lap_bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        self.queue.submit(Some(encoder.finish()));

        // Read back lap & entropy scalars, normalize into info_map on CPU
        let lap = self.read_f32_buffer(&lap_buf, n).await?;
        let ent = self.read_f32_buffer(&ent_buf, n).await?;

        let l_mean = (lap.iter().map(|&v| v as f64).sum::<f64>() / n.max(1) as f64) as f32 + 1e-6;
        let e_mean = (ent.iter().map(|&v| v as f64).sum::<f64>() / n.max(1) as f64) as f32 + 1e-6;
        let exag = cfg.exaggeration as f32;
        let floor = if (exag - 1.0).abs() < 1e-6 {
            0.08
        } else {
            0.08 / exag.max(0.25)
        };

        let mut info_map = vec![0.0f32; n];
        let mut info_sum = 0.0f64;
        for i in 0..n {
            let mut v = 0.75 * (lap[i] / l_mean) + 0.25 * (ent[i] / e_mean) + floor;
            if (exag - 1.0).abs() >= 1e-6 {
                v = v.max(1e-6).powf(exag);
            }
            info_map[i] = v;
            info_sum += v as f64;
        }
        let info_mean = (info_sum / n.max(1) as f64) as f32 + 1e-8;
        for v in &mut info_map {
            *v /= info_mean;
        }

        // 5. Relax 2D sampling grid on CPU (~1-3ms)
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

        // 6. GPU color sampling (kmeans++ or nearest per cell)
        let n_out = cfg.out_width * cfg.out_height;
        let (x0, y0, x1, y1) = compute_dual_bounds(
            &grid.xs,
            &grid.ys,
            cfg.out_width,
            cfg.out_height,
            in_width,
            in_height,
            cfg.repeat_x,
            cfg.repeat_y,
        );
        let mean_cell_info =
            (grid.cell_info.iter().sum::<f64>() / n_out.max(1) as f64) as f32 + 1e-8;

        let cells: Vec<CellMeta> = (0..n_out)
            .map(|i| CellMeta {
                cx: grid.xs[i] as f32,
                cy: grid.ys[i] as f32,
                x0: x0[i] as f32,
                y0: y0[i] as f32,
                x1: x1[i] as f32,
                y1: y1[i] as f32,
                cell_info: grid.cell_info[i] as f32,
                _pad: 0.0,
            })
            .collect();

        let sample_params = SampleParams {
            in_w: in_width as u32,
            in_h: in_height as u32,
            out_w: cfg.out_width as u32,
            out_h: cfg.out_height as u32,
            mode: match cfg.sample_mode {
                SampleMode::KMeans => 0,
                SampleMode::Nearest => 1,
            },
            max_k: cfg.max_k as u32,
            has_alpha: u32::from(has_alpha),
            repeat_x: u32::from(cfg.repeat_x),
            repeat_y: u32::from(cfg.repeat_y),
            seed: cfg.seed as u32,
            alpha_threshold: cfg.alpha_threshold,
            mean_info: mean_cell_info,
        };

        let sp_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sample_params"),
                contents: bytemuck::bytes_of(&sample_params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let cells_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cells"),
                contents: bytemuck::cast_slice(&cells),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let sampled_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sampled_out"),
            size: (n_out * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let sample_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sample_bg"),
            layout: &self.sample_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: sp_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: oklab_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cells_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: sampled_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc2 = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc2.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.sample_pipeline);
            pass.set_bind_group(0, &sample_bg, &[]);
            pass.dispatch_workgroups(
                (cfg.out_width as u32).div_ceil(16),
                (cfg.out_height as u32).div_ceil(16),
                1,
            );
        }
        self.queue.submit(Some(enc2.finish()));

        let raw_vec4 = self.read_f32_buffer(&sampled_buf, n_out * 4).await?;
        let mut raw_oklab = Vec::with_capacity(n_out);
        let mut transparent_mask = if has_alpha {
            Some(Vec::with_capacity(n_out))
        } else {
            None
        };
        for i in 0..n_out {
            let off = i * 4;
            raw_oklab.push([raw_vec4[off], raw_vec4[off + 1], raw_vec4[off + 2]]);
            if let Some(tm) = transparent_mask.as_mut() {
                tm.push(raw_vec4[off + 3] < 0.5);
            }
        }

        // 7. Palette quantization + OKLch chroma restore on CPU (~1-2ms)
        let quant = quantize_palette(
            &raw_oklab,
            cfg.palette_size,
            transparent_mask.as_deref(),
            cfg.chroma_restore,
            cfg.chroma_percentile,
            cfg.seed,
        );

        let mut rgba = Vec::with_capacity(n_out * 4);
        for i in 0..n_out {
            if transparent_mask.as_ref().is_some_and(|m| m[i]) {
                rgba.extend_from_slice(&[0, 0, 0, 0]);
            } else {
                let c = quant.rgb[i];
                rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
        }

        Ok(PixelateOutput {
            width: cfg.out_width,
            height: cfg.out_height,
            rgba,
            has_alpha,
            palette: quant.palette,
            indices: quant.indices,
            info_map,
            grid,
            raw_oklab,
        })
    }

    /// Stage 1+2 on GPU: convert RGBA8 -> OKLab (kept on GPU) and compute normalized info_map.
    pub async fn compute_info_on_gpu(
        &self,
        src_rgba: &[u8],
        in_width: usize,
        in_height: usize,
        has_alpha: bool,
        cfg: &PixelateConfig,
    ) -> Result<(wgpu::Buffer, Vec<f32>), String> {
        let n = in_width * in_height;
        let wg_x = (in_width as u32).div_ceil(16);
        let wg_y = (in_height as u32).div_ceil(16);
        let vec4_bytes = (n * 16) as u64;
        let f32_bytes = (n * 4) as u64;

        let src_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("src_rgba"),
                contents: src_rgba,
                usage: wgpu::BufferUsages::STORAGE,
            });
        let oklab_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("oklab"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let feat_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("feat"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let smooth_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tmp_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tmp"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let blurred_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("blurred"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let mean_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mean_local"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let sq_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("smooth_sq"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let mean_sq_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mean_sq"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let lap_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lap_acc"),
                contents: bytemuck::cast_slice(&vec![0.0f32; n]),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        let ent_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("entropy"),
            size: f32_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let base_params = InfoParams {
            width: in_width as u32,
            height: in_height as u32,
            radius: 0,
            has_alpha: u32::from(has_alpha),
            repeat_x: u32::from(cfg.repeat_x),
            repeat_y: u32::from(cfg.repeat_y),
            exaggeration: cfg.exaggeration as f32,
            scale_weight: 1.0 / 3.0,
        };
        let oklab_param_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("oklab_params"),
                contents: bytemuck::bytes_of(&base_params),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());

        let oklab_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("oklab_bg"),
            layout: &self.oklab_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: oklab_param_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: oklab_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: feat_buf.as_entire_binding() },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.oklab_pipeline);
            pass.set_bind_group(0, &oklab_bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        if cfg.denoise && cfg.denoise_radius > 0 {
            let mut p = base_params;
            p.radius = cfg.denoise_radius as u32;
            self.dispatch_blur_2d(&mut encoder, &feat_buf, &tmp_buf, &smooth_buf, p, wg_x, wg_y);
        } else {
            encoder.copy_buffer_to_buffer(&feat_buf, 0, &smooth_buf, 0, vec4_bytes);
        }

        {
            let mut p_var = base_params;
            p_var.radius = 2;
            self.dispatch_blur_2d(&mut encoder, &smooth_buf, &tmp_buf, &mean_buf, p_var, wg_x, wg_y);
            let sq_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sq_bg"),
                layout: &self.square_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: oklab_param_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: smooth_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: sq_buf.as_entire_binding() },
                ],
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.square_pipeline);
                pass.set_bind_group(0, &sq_bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            self.dispatch_blur_2d(&mut encoder, &sq_buf, &tmp_buf, &mean_sq_buf, p_var, wg_x, wg_y);
            let ent_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ent_bg"),
                layout: &self.entropy_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: oklab_param_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: mean_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: mean_sq_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: ent_buf.as_entire_binding() },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.entropy_pipeline);
            pass.set_bind_group(0, &ent_bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        for r in [1u32, 2, 4] {
            let mut p_lap = base_params;
            p_lap.radius = r;
            self.dispatch_blur_2d(&mut encoder, &smooth_buf, &tmp_buf, &blurred_buf, p_lap, wg_x, wg_y);
            let lap_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lap_bg"),
                layout: &self.lap_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: oklab_param_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: smooth_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: blurred_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: lap_buf.as_entire_binding() },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.lap_pipeline);
            pass.set_bind_group(0, &lap_bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        self.queue.submit(Some(encoder.finish()));

        let lap = self.read_f32_buffer(&lap_buf, n).await?;
        let ent = self.read_f32_buffer(&ent_buf, n).await?;

        let l_mean = (lap.iter().map(|&v| v as f64).sum::<f64>() / n.max(1) as f64) as f32 + 1e-6;
        let e_mean = (ent.iter().map(|&v| v as f64).sum::<f64>() / n.max(1) as f64) as f32 + 1e-6;
        let exag = cfg.exaggeration as f32;
        let floor = if (exag - 1.0).abs() < 1e-6 { 0.08 } else { 0.08 / exag.max(0.25) };

        let mut info_map = vec![0.0f32; n];
        let mut info_sum = 0.0f64;
        for i in 0..n {
            let mut v = 0.75 * (lap[i] / l_mean) + 0.25 * (ent[i] / e_mean) + floor;
            if (exag - 1.0).abs() >= 1e-6 {
                v = v.max(1e-6).powf(exag);
            }
            info_map[i] = v;
            info_sum += v as f64;
        }
        let info_mean = (info_sum / n.max(1) as f64) as f32 + 1e-8;
        for v in &mut info_map {
            *v /= info_mean;
        }

        Ok((oklab_buf, info_map))
    }

    /// Stage 4 on GPU: sample colors from an already-uploaded GPU `oklab_buf`.
    pub async fn sample_from_oklab_buf(
        &self,
        oklab_buf: &wgpu::Buffer,
        in_width: usize,
        in_height: usize,
        has_alpha: bool,
        grid: &SamplingGrid,
        cfg: &PixelateConfig,
        seed_override: u32,
    ) -> Result<(Vec<[f32; 3]>, Option<Vec<bool>>), String> {
        let n_out = cfg.out_width * cfg.out_height;
        let (x0, y0, x1, y1) = compute_dual_bounds(
            &grid.xs,
            &grid.ys,
            cfg.out_width,
            cfg.out_height,
            in_width,
            in_height,
            cfg.repeat_x,
            cfg.repeat_y,
        );
        let mean_cell_info =
            (grid.cell_info.iter().sum::<f64>() / n_out.max(1) as f64) as f32 + 1e-8;
        let cells: Vec<CellMeta> = (0..n_out)
            .map(|i| CellMeta {
                cx: grid.xs[i] as f32,
                cy: grid.ys[i] as f32,
                x0: x0[i] as f32,
                y0: y0[i] as f32,
                x1: x1[i] as f32,
                y1: y1[i] as f32,
                cell_info: grid.cell_info[i] as f32,
                _pad: 0.0,
            })
            .collect();
        let sample_params = SampleParams {
            in_w: in_width as u32,
            in_h: in_height as u32,
            out_w: cfg.out_width as u32,
            out_h: cfg.out_height as u32,
            mode: match cfg.sample_mode {
                SampleMode::KMeans => 0,
                SampleMode::Nearest => 1,
            },
            max_k: cfg.max_k as u32,
            has_alpha: u32::from(has_alpha),
            repeat_x: u32::from(cfg.repeat_x),
            repeat_y: u32::from(cfg.repeat_y),
            seed: seed_override,
            alpha_threshold: cfg.alpha_threshold,
            mean_info: mean_cell_info,
        };

        let sp_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sample_params_buf"),
                contents: bytemuck::bytes_of(&sample_params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let cells_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cells_buf"),
                contents: bytemuck::cast_slice(&cells),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let sampled_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sampled_out_buf"),
            size: (n_out * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let sample_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sample_bg_buf"),
            layout: &self.sample_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: sp_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: oklab_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cells_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: sampled_buf.as_entire_binding() },
            ],
        });

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.sample_pipeline);
            pass.set_bind_group(0, &sample_bg, &[]);
            pass.dispatch_workgroups(
                (cfg.out_width as u32).div_ceil(16),
                (cfg.out_height as u32).div_ceil(16),
                1,
            );
        }
        self.queue.submit(Some(enc.finish()));

        let raw_vec4 = self.read_f32_buffer(&sampled_buf, n_out * 4).await?;
        let mut raw_oklab = Vec::with_capacity(n_out);
        let mut t_mask = if has_alpha { Some(Vec::with_capacity(n_out)) } else { None };
        for i in 0..n_out {
            let off = i * 4;
            raw_oklab.push([raw_vec4[off], raw_vec4[off + 1], raw_vec4[off + 2]]);
            if let Some(tm) = t_mask.as_mut() {
                tm.push(raw_vec4[off + 3] < 0.5);
            }
        }
        Ok((raw_oklab, t_mask))
    }

    /// Convert one RGBA frame to OKLab on GPU and sample colors using `grid`.
    pub async fn sample_frame_on_gpu(
        &self,
        src_rgba: &[u8],
        in_width: usize,
        in_height: usize,
        has_alpha: bool,
        grid: &SamplingGrid,
        cfg: &PixelateConfig,
        seed_override: u32,
    ) -> Result<(Vec<[f32; 3]>, Option<Vec<bool>>), String> {
        let n = in_width * in_height;
        let n_out = cfg.out_width * cfg.out_height;
        let wg_x = (in_width as u32).div_ceil(16);
        let wg_y = (in_height as u32).div_ceil(16);
        let vec4_bytes = (n * 16) as u64;

        let src_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("src_rgba_s"),
                contents: src_rgba,
                usage: wgpu::BufferUsages::STORAGE,
            });
        let oklab_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("oklab_s"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let feat_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("feat_s"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let oklab_params = InfoParams {
            width: in_width as u32,
            height: in_height as u32,
            radius: 0,
            has_alpha: u32::from(has_alpha),
            repeat_x: u32::from(cfg.repeat_x),
            repeat_y: u32::from(cfg.repeat_y),
            exaggeration: cfg.exaggeration as f32,
            scale_weight: 1.0 / 3.0,
        };
        let oklab_param_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("oklab_params_s"),
                contents: bytemuck::bytes_of(&oklab_params),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let (x0, y0, x1, y1) = compute_dual_bounds(
            &grid.xs,
            &grid.ys,
            cfg.out_width,
            cfg.out_height,
            in_width,
            in_height,
            cfg.repeat_x,
            cfg.repeat_y,
        );
        let mean_cell_info =
            (grid.cell_info.iter().sum::<f64>() / n_out.max(1) as f64) as f32 + 1e-8;
        let cells: Vec<CellMeta> = (0..n_out)
            .map(|i| CellMeta {
                cx: grid.xs[i] as f32,
                cy: grid.ys[i] as f32,
                x0: x0[i] as f32,
                y0: y0[i] as f32,
                x1: x1[i] as f32,
                y1: y1[i] as f32,
                cell_info: grid.cell_info[i] as f32,
                _pad: 0.0,
            })
            .collect();
        let sample_params = SampleParams {
            in_w: in_width as u32,
            in_h: in_height as u32,
            out_w: cfg.out_width as u32,
            out_h: cfg.out_height as u32,
            mode: match cfg.sample_mode {
                SampleMode::KMeans => 0,
                SampleMode::Nearest => 1,
            },
            max_k: cfg.max_k as u32,
            has_alpha: u32::from(has_alpha),
            repeat_x: u32::from(cfg.repeat_x),
            repeat_y: u32::from(cfg.repeat_y),
            seed: seed_override,
            alpha_threshold: cfg.alpha_threshold,
            mean_info: mean_cell_info,
        };

        let sp_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("sample_params_s"),
                contents: bytemuck::bytes_of(&sample_params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let cells_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cells_s"),
                contents: bytemuck::cast_slice(&cells),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let sampled_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sampled_out_s"),
            size: (n_out * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let oklab_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("oklab_bg_s"),
            layout: &self.oklab_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: oklab_param_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: oklab_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: feat_buf.as_entire_binding() },
            ],
        });
        let sample_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sample_bg_s"),
            layout: &self.sample_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: sp_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: oklab_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cells_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: sampled_buf.as_entire_binding() },
            ],
        });

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.oklab_pipeline);
            pass.set_bind_group(0, &oklab_bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);

            pass.set_pipeline(&self.sample_pipeline);
            pass.set_bind_group(0, &sample_bg, &[]);
            pass.dispatch_workgroups(
                (cfg.out_width as u32).div_ceil(16),
                (cfg.out_height as u32).div_ceil(16),
                1,
            );
        }
        self.queue.submit(Some(enc.finish()));

        let raw_vec4 = self.read_f32_buffer(&sampled_buf, n_out * 4).await?;
        let mut raw_oklab = Vec::with_capacity(n_out);
        let mut t_mask = if has_alpha { Some(Vec::with_capacity(n_out)) } else { None };
        for i in 0..n_out {
            let off = i * 4;
            raw_oklab.push([raw_vec4[off], raw_vec4[off + 1], raw_vec4[off + 2]]);
            if let Some(tm) = t_mask.as_mut() {
                tm.push(raw_vec4[off + 3] < 0.5);
            }
        }
        Ok((raw_oklab, t_mask))
    }

    /// Run GPU-accelerated video pixelation reusing this single `GpuContext` across all frames.
    pub async fn pixelate_video_frames(
        &self,
        frames_rgba: &[&[u8]],
        in_w: usize,
        in_h: usize,
        has_alpha: bool,
        cfg: &VideoConfig,
    ) -> Result<VideoOutput, String> {
        let t_len = frames_rgba.len();
        let base = &cfg.base;
        if t_len == 0 {
            return Ok(VideoOutput {
                width: base.out_width,
                height: base.out_height,
                has_alpha,
                shared_palette: None,
                frames: vec![],
            });
        }

        // 1. Per-frame GPU info map -> CPU 2D grid relaxation
        let mut grids = Vec::with_capacity(t_len);
        for src in frames_rgba {
            let (_oklab_buf, info_map) = self
                .compute_info_on_gpu(src, in_w, in_h, has_alpha, base)
                .await?;
            let grid = relax_sampling_grid(
                &info_map,
                in_w,
                in_h,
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

        // 2. Temporal grid smoothing across adjacent frames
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

        // 3. Per-frame GPU color sampling using the smoothed grids
        let mut sampled_frames = Vec::with_capacity(t_len);
        for (t, src) in frames_rgba.iter().enumerate() {
            let seed_t = (base.seed as u32).wrapping_add((t as u32).wrapping_mul(0x517C_C1B7));
            let res = self
                .sample_frame_on_gpu(src, in_w, in_h, has_alpha, &grids[t], base, seed_t)
                .await?;
            sampled_frames.push(res);
        }

        // 4. Shared or per-frame palette quantization + OKLch chroma restore
        Ok(quantize_sampled_video_frames(
            sampled_frames,
            base.out_width,
            base.out_height,
            has_alpha,
            cfg,
        ))
    }
}
