//! Per-pixel information density map using multi-scale Laplacian (DoG) + local variance in OKLab.

#[inline]
fn wrap_or_clamp(idx: isize, len: usize, repeat: bool) -> usize {
    if repeat {
        idx.rem_euclid(len as isize) as usize
    } else {
        idx.clamp(0, len as isize - 1) as usize
    }
}

/// Fast separable 2D box blur on an AoS `[f32; 4]` image (H * W).
fn box_blur_2d_4(
    src: &[[f32; 4]],
    width: usize,
    height: usize,
    radius: usize,
    repeat_x: bool,
    repeat_y: bool,
) -> Vec<[f32; 4]> {
    if radius == 0 || width == 0 || height == 0 {
        return src.to_vec();
    }

    let k = (2 * radius + 1) as f64;
    let inv_k = 1.0 / k;
    let r = radius as isize;

    // Horizontal pass
    let mut tmp = vec![[0.0f32; 4]; width * height];
    for y in 0..height {
        let row_off = y * width;
        let mut acc = [0.0f64; 4];
        for dx in -r..=r {
            let x = wrap_or_clamp(dx, width, repeat_x);
            let p = src[row_off + x];
            for c in 0..4 {
                acc[c] += p[c] as f64;
            }
        }
        for x in 0..width {
            tmp[row_off + x] = [
                (acc[0] * inv_k) as f32,
                (acc[1] * inv_k) as f32,
                (acc[2] * inv_k) as f32,
                (acc[3] * inv_k) as f32,
            ];
            let x_rem = wrap_or_clamp(x as isize - r, width, repeat_x);
            let x_add = wrap_or_clamp(x as isize + r + 1, width, repeat_x);
            let p_rem = src[row_off + x_rem];
            let p_add = src[row_off + x_add];
            for c in 0..4 {
                acc[c] += p_add[c] as f64 - p_rem[c] as f64;
            }
        }
    }

    // Vertical pass
    let mut out = vec![[0.0f32; 4]; width * height];
    for x in 0..width {
        let mut acc = [0.0f64; 4];
        for dy in -r..=r {
            let y = wrap_or_clamp(dy, height, repeat_y);
            let p = tmp[y * width + x];
            for c in 0..4 {
                acc[c] += p[c] as f64;
            }
        }
        for y in 0..height {
            out[y * width + x] = [
                (acc[0] * inv_k) as f32,
                (acc[1] * inv_k) as f32,
                (acc[2] * inv_k) as f32,
                (acc[3] * inv_k) as f32,
            ];
            let y_rem = wrap_or_clamp(y as isize - r, height, repeat_y);
            let y_add = wrap_or_clamp(y as isize + r + 1, height, repeat_y);
            let p_rem = tmp[y_rem * width + x];
            let p_add = tmp[y_add * width + x];
            for c in 0..4 {
                acc[c] += p_add[c] as f64 - p_rem[c] as f64;
            }
        }
    }

    out
}

/// Compute normalized per-pixel information density map (mean = 1.0).
#[allow(clippy::too_many_arguments)]
pub fn compute_information_map(
    oklab: &[[f32; 3]],
    alpha: Option<&[f32]>,
    width: usize,
    height: usize,
    denoise_radius: usize,
    exaggeration: f32,
    repeat_x: bool,
    repeat_y: bool,
) -> Vec<f32> {
    let n = width * height;
    let mut feat = Vec::with_capacity(n);
    let weights: [f32; 4] = if let Some(a_slice) = alpha {
        for i in 0..n {
            let a = a_slice[i];
            let c = oklab[i];
            feat.push([c[0] * a, c[1] * a, c[2] * a, a]);
        }
        [1.0, 1.5, 1.5, 1.25]
    } else {
        for i in 0..n {
            let c = oklab[i];
            feat.push([c[0], c[1], c[2], 0.0]);
        }
        [1.0, 1.5, 1.5, 0.0]
    };

    let smooth = if denoise_radius > 0 {
        box_blur_2d_4(&feat, width, height, denoise_radius, repeat_x, repeat_y)
    } else {
        feat
    };

    // Local color variance (entropy proxy)
    let mean_local = box_blur_2d_4(&smooth, width, height, 2, repeat_x, repeat_y);
    let smooth_sq: Vec<[f32; 4]> = smooth
        .iter()
        .map(|p| [p[0] * p[0], p[1] * p[1], p[2] * p[2], p[3] * p[3]])
        .collect();
    let mean_sq = box_blur_2d_4(&smooth_sq, width, height, 2, repeat_x, repeat_y);

    let mut entropy = vec![0.0f32; n];
    let mut e_sum = 0.0f64;
    for i in 0..n {
        let mut v = 0.0f32;
        for c in 0..4 {
            let vc = (mean_sq[i][c] - mean_local[i][c] * mean_local[i][c]).max(0.0);
            v += vc * weights[c];
        }
        let e = (v * 80.0).ln_1p();
        entropy[i] = e;
        e_sum += e as f64;
    }
    let e_mean = (e_sum / n.max(1) as f64) as f32 + 1e-6;

    // Multi-scale Laplacian / DoG (radii 1, 2, 4)
    let radii = [1usize, 2, 4];
    let mut lap = vec![0.0f32; n];
    let inv_scales = 1.0 / (radii.len() as f32);
    for &r in &radii {
        let blurred = box_blur_2d_4(&smooth, width, height, r, repeat_x, repeat_y);
        for i in 0..n {
            let mut d2 = 0.0f32;
            for c in 0..4 {
                let d = smooth[i][c] - blurred[i][c];
                d2 += d * d * weights[c];
            }
            lap[i] += d2.sqrt() * inv_scales;
        }
    }
    let l_sum: f64 = lap.iter().map(|&v| v as f64).sum();
    let l_mean = (l_sum / n.max(1) as f64) as f32 + 1e-6;

    let base_floor: f32 = 0.08;
    let floor = if (exaggeration - 1.0).abs() < 1e-6 {
        base_floor
    } else {
        base_floor / exaggeration.max(0.25)
    };

    let mut info = vec![0.0f32; n];
    let mut sum = 0.0f64;
    for i in 0..n {
        let mut v = 0.75 * (lap[i] / l_mean) + 0.25 * (entropy[i] / e_mean) + floor;
        if (exaggeration - 1.0).abs() >= 1e-6 {
            v = v.max(1e-6).powf(exaggeration);
        }
        info[i] = v;
        sum += v as f64;
    }

    let mean = (sum / n.max(1) as f64) as f32 + 1e-8;
    for v in &mut info {
        *v /= mean;
    }
    info
}
