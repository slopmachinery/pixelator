//! Adaptive 2D sampling grid relaxation (plus temporal smoothing for video).

#[derive(Clone, Debug)]
pub struct SamplingGrid {
    pub out_width: usize,
    pub out_height: usize,
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    pub cell_info: Vec<f64>,
}

/// 2D Summed-Area Table of size (H + 1) * (W + 1).
pub struct IntegralImage {
    width: usize,
    height: usize,
    stride: usize,
    data: Vec<f64>,
}

impl IntegralImage {
    pub fn build(info_map: &[f32], width: usize, height: usize) -> Self {
        let stride = width + 1;
        let mut data = vec![0.0f64; (height + 1) * stride];
        for y in 0..height {
            let mut row_sum = 0.0f64;
            for x in 0..width {
                row_sum += info_map[y * width + x] as f64;
                data[(y + 1) * stride + (x + 1)] = data[y * stride + (x + 1)] + row_sum;
            }
        }
        Self {
            width,
            height,
            stride,
            data,
        }
    }

    #[inline]
    fn rect_sum(&self, ix0: usize, iy0: usize, ix1: usize, iy1: usize) -> f64 {
        let s = self.stride;
        self.data[iy1 * s + ix1]
            - self.data[iy0 * s + ix1]
            - self.data[iy1 * s + ix0]
            + self.data[iy0 * s + ix0]
    }

    #[inline]
    pub fn query_box(
        &self,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        repeat_x: bool,
        repeat_y: bool,
    ) -> f64 {
        let (x_segs, x_cnt) = split_periodic_1d(x0.floor() as isize, x1.ceil() as isize, self.width, repeat_x);
        let (y_segs, y_cnt) = split_periodic_1d(y0.floor() as isize, y1.ceil() as isize, self.height, repeat_y);

        let mut total = 0.0f64;
        for yi in 0..y_cnt {
            let (iy0, iy1) = y_segs[yi];
            for xi in 0..x_cnt {
                let (ix0, ix1) = x_segs[xi];
                total += self.rect_sum(ix0, iy0, ix1, iy1);
            }
        }
        total
    }
}

#[inline]
fn split_periodic_1d(
    a: isize,
    b: isize,
    size: usize,
    repeat: bool,
) -> ([(usize, usize); 2], usize) {
    if !repeat {
        let ia = a.clamp(0, size as isize - 1) as usize;
        let ib = b.clamp(ia as isize + 1, size as isize) as usize;
        return ([(ia, ib), (0, 0)], 1);
    }

    let length = (b - a).clamp(1, size as isize) as usize;
    let ia = a.rem_euclid(size as isize) as usize;
    let ib = ia + length;
    if ib <= size {
        ([(ia, ib), (0, 0)], 1)
    } else {
        ([(ia, size), (0, ib - size)], 2)
    }
}

#[inline]
fn periodic_delta(delta: f64, period: f64, repeat: bool) -> f64 {
    if !repeat {
        return delta;
    }
    (delta + 0.5 * period).rem_euclid(period) - 0.5 * period
}

/// Compute dual cell bounds `(x0, y0, x1, y1)` for each grid point.
pub fn compute_dual_bounds(
    xs: &[f64],
    ys: &[f64],
    out_w: usize,
    out_h: usize,
    in_w: usize,
    in_h: usize,
    repeat_x: bool,
    repeat_y: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = out_w * out_h;
    let mut x0 = vec![0.0f64; n];
    let mut y0 = vec![0.0f64; n];
    let mut x1 = vec![0.0f64; n];
    let mut y1 = vec![0.0f64; n];

    let wf = in_w as f64;
    let hf = in_h as f64;

    for i in 0..out_h {
        let row = i * out_w;
        if out_w == 1 {
            if repeat_x {
                x0[row] = xs[row] - 0.5 * wf;
                x1[row] = xs[row] + 0.5 * wf;
            } else {
                x0[row] = 0.0;
                x1[row] = wf;
            }
        } else {
            for j in 0..(out_w - 1) {
                let mid = 0.5 * (xs[row + j] + xs[row + j + 1]);
                x1[row + j] = mid;
                x0[row + j + 1] = mid;
            }
            if repeat_x {
                let seam_l = 0.5 * ((xs[row + out_w - 1] - wf) + xs[row]);
                x0[row] = seam_l;
                x1[row + out_w - 1] = seam_l + wf;
            } else {
                x0[row] = 0.0;
                x1[row + out_w - 1] = wf;
            }
        }
    }

    for j in 0..out_w {
        if out_h == 1 {
            if repeat_y {
                y0[j] = ys[j] - 0.5 * hf;
                y1[j] = ys[j] + 0.5 * hf;
            } else {
                y0[j] = 0.0;
                y1[j] = hf;
            }
        } else {
            for i in 0..(out_h - 1) {
                let mid = 0.5 * (ys[i * out_w + j] + ys[(i + 1) * out_w + j]);
                y1[i * out_w + j] = mid;
                y0[(i + 1) * out_w + j] = mid;
            }
            if repeat_y {
                let seam_t = 0.5 * ((ys[(out_h - 1) * out_w + j] - hf) + ys[j]);
                y0[j] = seam_t;
                y1[(out_h - 1) * out_w + j] = seam_t + hf;
            } else {
                y0[j] = 0.0;
                y1[(out_h - 1) * out_w + j] = hf;
            }
        }
    }

    (x0, y0, x1, y1)
}

#[allow(clippy::too_many_arguments)]
pub fn relax_sampling_grid(
    info_map: &[f32],
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
    max_iters: usize,
    strength: f64,
    smoothness: f64,
    exaggeration: f64,
    repeat_x: bool,
    repeat_y: bool,
) -> SamplingGrid {
    let sat = IntegralImage::build(info_map, in_w, in_h);
    let step_x = in_w as f64 / out_w as f64;
    let step_y = in_h as f64 / out_h as f64;

    let n = out_w * out_h;
    let mut xs = vec![0.0f64; n];
    let mut ys = vec![0.0f64; n];
    for i in 0..out_h {
        let iy = (i as f64 + 0.5) * step_y;
        for j in 0..out_w {
            xs[i * out_w + j] = (j as f64 + 0.5) * step_x;
            ys[i * out_w + j] = iy;
        }
    }

    let query_cells = |xs: &[f64], ys: &[f64]| -> Vec<f64> {
        let (x0, y0, x1, y1) =
            compute_dual_bounds(xs, ys, out_w, out_h, in_w, in_h, repeat_x, repeat_y);
        let mut ci = vec![0.0f64; n];
        for idx in 0..n {
            ci[idx] = sat.query_box(x0[idx], y0[idx], x1[idx], y1[idx], repeat_x, repeat_y);
        }
        ci
    };

    if exaggeration <= 0.0 || max_iters == 0 {
        let cell_info = query_cells(&xs, &ys);
        return SamplingGrid {
            out_width: out_w,
            out_height: out_h,
            xs,
            ys,
            cell_info,
        };
    }

    let (gap_ratio, eff_strength, max_step_ratio, lr_weight, strides): (
        f64,
        f64,
        f64,
        f64,
        &[usize],
    ) = if exaggeration > 1.0 {
        let sq = exaggeration.sqrt();
        (
            (0.25 / sq).max(0.08),
            strength * sq,
            (0.25 * sq).min(0.6),
            (0.45 * (exaggeration - 1.0)).min(1.5),
            &[1, 2, 4, 8],
        )
    } else {
        (0.25, strength * exaggeration, 0.25, 0.0, &[1])
    };

    let min_gap_x = (step_x * gap_ratio).max(0.5);
    let min_gap_y = (step_y * gap_ratio).max(0.5);
    let wf = in_w as f64;
    let hf = in_h as f64;

    let mut fx = vec![0.0f64; n];
    let mut fy = vec![0.0f64; n];
    let mut new_xs = vec![0.0f64; n];
    let mut new_ys = vec![0.0f64; n];

    for it in 0..max_iters {
        let cell_info = query_cells(&xs, &ys);
        let mean_info = cell_info.iter().sum::<f64>() / (n.max(1) as f64) + 1e-8;
        let pressure: Vec<f64> = cell_info
            .iter()
            .map(|&c| (mean_info - c) / (mean_info + c + 1e-8))
            .collect();

        fx.fill(0.0);
        fy.fill(0.0);

        for &stride in strides {
            let w_s = if stride == 1 {
                1.0
            } else {
                lr_weight / (stride as f64).sqrt()
            };

            // Horizontal repulsion
            if repeat_x {
                if out_w > 2 * stride {
                    for i in 0..out_h {
                        let row = i * out_w;
                        for j in 0..out_w {
                            let j2 = (j + stride) % out_w;
                            let a = row + j;
                            let b = row + j2;
                            let dx = periodic_delta(xs[b] - xs[a], wf, true);
                            let dy = periodic_delta(ys[b] - ys[a], hf, repeat_y);
                            let dist = dx.hypot(dy) + 1e-8;
                            let dp = w_s * (pressure[a] - pressure[b]);
                            let ux = dp * (dx / dist);
                            let uy = dp * (dy / dist);
                            fx[a] += ux;
                            fy[a] += uy;
                            fx[b] += ux;
                            fy[b] += uy;
                        }
                    }
                }
            } else if out_w > stride {
                for i in 0..out_h {
                    let row = i * out_w;
                    for j in 0..(out_w - stride) {
                        let a = row + j;
                        let b = row + j + stride;
                        let dx = xs[b] - xs[a];
                        let dy = periodic_delta(ys[b] - ys[a], hf, repeat_y);
                        let dist = dx.hypot(dy) + 1e-8;
                        let dp = w_s * (pressure[a] - pressure[b]);
                        let ux = dp * (dx / dist);
                        let uy = dp * (dy / dist);
                        fx[a] += ux;
                        fy[a] += uy;
                        fx[b] += ux;
                        fy[b] += uy;
                    }
                }
            }

            // Vertical repulsion
            if repeat_y {
                if out_h > 2 * stride {
                    for i in 0..out_h {
                        let i2 = (i + stride) % out_h;
                        for j in 0..out_w {
                            let a = i * out_w + j;
                            let b = i2 * out_w + j;
                            let dx = periodic_delta(xs[b] - xs[a], wf, repeat_x);
                            let dy = periodic_delta(ys[b] - ys[a], hf, true);
                            let dist = dx.hypot(dy) + 1e-8;
                            let dp = w_s * (pressure[a] - pressure[b]);
                            let ux = dp * (dx / dist);
                            let uy = dp * (dy / dist);
                            fx[a] += ux;
                            fy[a] += uy;
                            fx[b] += ux;
                            fy[b] += uy;
                        }
                    }
                }
            } else if out_h > stride {
                for i in 0..(out_h - stride) {
                    for j in 0..out_w {
                        let a = i * out_w + j;
                        let b = (i + stride) * out_w + j;
                        let dx = periodic_delta(xs[b] - xs[a], wf, repeat_x);
                        let dy = ys[b] - ys[a];
                        let dist = dx.hypot(dy) + 1e-8;
                        let dp = w_s * (pressure[a] - pressure[b]);
                        let ux = dp * (dx / dist);
                        let uy = dp * (dy / dist);
                        fx[a] += ux;
                        fy[a] += uy;
                        fx[b] += ux;
                        fy[b] += uy;
                    }
                }
            }
        }

        // Optional Laplacian smoothing
        let decay = 0.96f64.powi(it as i32);
        let max_dx = max_step_ratio * step_x;
        let max_dy = max_step_ratio * step_y;

        for i in 0..out_h {
            for j in 0..out_w {
                let idx = i * out_w + j;
                let (mut lap_x, mut lap_y) = (0.0f64, 0.0f64);
                if smoothness > 0.0 {
                    let mut cnt = 0.0f64;
                    if out_w > 1 {
                        if repeat_x || j > 0 {
                            let jl = if j == 0 { out_w - 1 } else { j - 1 };
                            let nb = i * out_w + jl;
                            lap_x += periodic_delta(xs[nb] - xs[idx], wf, repeat_x);
                            lap_y += periodic_delta(ys[nb] - ys[idx], hf, repeat_y);
                            cnt += 1.0;
                        }
                        if repeat_x || j + 1 < out_w {
                            let jr = if j + 1 == out_w { 0 } else { j + 1 };
                            let nb = i * out_w + jr;
                            lap_x += periodic_delta(xs[nb] - xs[idx], wf, repeat_x);
                            lap_y += periodic_delta(ys[nb] - ys[idx], hf, repeat_y);
                            cnt += 1.0;
                        }
                    }
                    if out_h > 1 {
                        if repeat_y || i > 0 {
                            let iu = if i == 0 { out_h - 1 } else { i - 1 };
                            let nb = iu * out_w + j;
                            lap_x += periodic_delta(xs[nb] - xs[idx], wf, repeat_x);
                            lap_y += periodic_delta(ys[nb] - ys[idx], hf, repeat_y);
                            cnt += 1.0;
                        }
                        if repeat_y || i + 1 < out_h {
                            let id = if i + 1 == out_h { 0 } else { i + 1 };
                            let nb = id * out_w + j;
                            lap_x += periodic_delta(xs[nb] - xs[idx], wf, repeat_x);
                            lap_y += periodic_delta(ys[nb] - ys[idx], hf, repeat_y);
                            cnt += 1.0;
                        }
                    }
                    if cnt > 0.0 {
                        lap_x /= cnt;
                        lap_y /= cnt;
                    }
                }

                let mx = (decay * (eff_strength * 0.3 * step_x * fx[idx] + smoothness * lap_x))
                    .clamp(-max_dx, max_dx);
                let my = (decay * (eff_strength * 0.3 * step_y * fy[idx] + smoothness * lap_y))
                    .clamp(-max_dy, max_dy);

                new_xs[idx] = if repeat_x {
                    xs[idx] + mx
                } else {
                    (xs[idx] + mx).clamp(0.5, wf - 0.5)
                };
                new_ys[idx] = if repeat_y {
                    ys[idx] + my
                } else {
                    (ys[idx] + my).clamp(0.5, hf - 0.5)
                };
            }
        }

        // Strict monotonicity clamping along X and Y
        if out_w > 1 {
            for i in 0..out_h {
                let row = i * out_w;
                for j in 1..out_w {
                    if new_xs[row + j] < new_xs[row + j - 1] + min_gap_x {
                        new_xs[row + j] = new_xs[row + j - 1] + min_gap_x;
                    }
                }
                let hi = if repeat_x {
                    new_xs[row] + wf - min_gap_x
                } else {
                    wf - 0.5
                };
                if new_xs[row + out_w - 1] > hi {
                    new_xs[row + out_w - 1] = hi;
                }
                for j in (0..(out_w - 1)).rev() {
                    if new_xs[row + j] > new_xs[row + j + 1] - min_gap_x {
                        new_xs[row + j] = new_xs[row + j + 1] - min_gap_x;
                    }
                }
            }
        }

        if out_h > 1 {
            for j in 0..out_w {
                for i in 1..out_h {
                    if new_ys[i * out_w + j] < new_ys[(i - 1) * out_w + j] + min_gap_y {
                        new_ys[i * out_w + j] = new_ys[(i - 1) * out_w + j] + min_gap_y;
                    }
                }
                let hi = if repeat_y {
                    new_ys[j] + hf - min_gap_y
                } else {
                    hf - 0.5
                };
                if new_ys[(out_h - 1) * out_w + j] > hi {
                    new_ys[(out_h - 1) * out_w + j] = hi;
                }
                for i in (0..(out_h - 1)).rev() {
                    if new_ys[i * out_w + j] > new_ys[(i + 1) * out_w + j] - min_gap_y {
                        new_ys[i * out_w + j] = new_ys[(i + 1) * out_w + j] - min_gap_y;
                    }
                }
            }
        }

        let mut max_shift = 0.0f64;
        for idx in 0..n {
            let sx = (new_xs[idx] - xs[idx]).abs();
            let sy = (new_ys[idx] - ys[idx]).abs();
            if sx > max_shift {
                max_shift = sx;
            }
            if sy > max_shift {
                max_shift = sy;
            }
        }
        std::mem::swap(&mut xs, &mut new_xs);
        std::mem::swap(&mut ys, &mut new_ys);

        if max_shift < 0.05 {
            break;
        }
    }

    let cell_info = query_cells(&xs, &ys);
    SamplingGrid {
        out_width: out_w,
        out_height: out_h,
        xs,
        ys,
        cell_info,
    }
}

/// Smooth grid coordinates across adjacent video frames (reduces temporal flicker).
#[allow(clippy::too_many_arguments)]
pub fn smooth_grids_temporally(
    grids: &mut [SamplingGrid],
    in_w: usize,
    in_h: usize,
    smoothness: f64,
    passes: usize,
    repeat_x: bool,
    repeat_y: bool,
    repeat_t: bool,
) {
    let t_len = grids.len();
    if t_len <= 1 || smoothness <= 0.0 || passes == 0 {
        return;
    }
    let wf = in_w as f64;
    let hf = in_h as f64;
    let n = grids[0].xs.len();
    let alpha = smoothness.clamp(0.0, 0.5);

    for _ in 0..passes {
        let prev_xs: Vec<Vec<f64>> = grids.iter().map(|g| g.xs.clone()).collect();
        let prev_ys: Vec<Vec<f64>> = grids.iter().map(|g| g.ys.clone()).collect();

        for t in 0..t_len {
            let has_prev = repeat_t || t > 0;
            let has_next = repeat_t || t + 1 < t_len;
            let tp = if t == 0 { t_len - 1 } else { t - 1 };
            let tn = if t + 1 == t_len { 0 } else { t + 1 };
            let cnt = (has_prev as u32 + has_next as u32) as f64;
            if cnt == 0.0 {
                continue;
            }
            for idx in 0..n {
                let mut dx = 0.0;
                let mut dy = 0.0;
                if has_prev {
                    dx += periodic_delta(prev_xs[tp][idx] - prev_xs[t][idx], wf, repeat_x);
                    dy += periodic_delta(prev_ys[tp][idx] - prev_ys[t][idx], hf, repeat_y);
                }
                if has_next {
                    dx += periodic_delta(prev_xs[tn][idx] - prev_xs[t][idx], wf, repeat_x);
                    dy += periodic_delta(prev_ys[tn][idx] - prev_ys[t][idx], hf, repeat_y);
                }
                grids[t].xs[idx] = prev_xs[t][idx] + alpha * (dx / cnt);
                grids[t].ys[idx] = prev_ys[t][idx] + alpha * (dy / cnt);
            }
        }
    }
}
