//! Info-adaptive weighted k-means++ color sampling, palette quantization, and OKLch chroma restore.

use crate::color::{oklab_in_srgb_gamut, oklab_to_oklch, oklab_to_u8_rgb, oklch_to_oklab};
use crate::grid::{compute_dual_bounds, SamplingGrid};
use crate::rng::Rng;

#[cfg(feature = "rayon")]
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleMode {
    KMeans,
    Nearest,
}

#[inline]
fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    let d2 = a[2] - b[2];
    d0 * d0 + d1 * d1 + d2 * d2
}

/// Weighted k-means++ in OKLab space. Returns `(centers, labels)`.
pub fn weighted_kmeans_pp(
    points: &[[f32; 3]],
    weights: &[f32],
    k: usize,
    rng: &mut Rng,
    max_iters: usize,
) -> (Vec<[f32; 3]>, Vec<usize>) {
    let n = points.len();
    if n == 0 {
        return (vec![], vec![]);
    }
    if k <= 1 || n == 1 {
        let mut sum = [0.0f64; 3];
        let mut w_sum = 0.0f64;
        for i in 0..n {
            let w = weights[i] as f64;
            w_sum += w;
            sum[0] += w * points[i][0] as f64;
            sum[1] += w * points[i][1] as f64;
            sum[2] += w * points[i][2] as f64;
        }
        let center = if w_sum <= 1e-12 {
            points[0]
        } else {
            [
                (sum[0] / w_sum) as f32,
                (sum[1] / w_sum) as f32,
                (sum[2] / w_sum) as f32,
            ]
        };
        return (vec![center], vec![0; n]);
    }

    let k = k.min(n);
    let mut centers = Vec::with_capacity(k);

    // Weighted first center
    let total_w: f64 = weights.iter().map(|&w| w as f64).sum();
    let first_idx = if total_w <= 1e-12 {
        rng.next_usize(n)
    } else {
        let mut r = rng.next_f64() * total_w;
        let mut chosen = n - 1;
        for (i, &w) in weights.iter().enumerate() {
            r -= w as f64;
            if r <= 0.0 {
                chosen = i;
                break;
            }
        }
        chosen
    };
    centers.push(points[first_idx]);

    let mut min_d2: Vec<f32> = points.iter().map(|&p| dist_sq(p, centers[0])).collect();

    for _ in 1..k {
        let mut total_p = 0.0f64;
        for i in 0..n {
            total_p += (weights[i] as f64) * (min_d2[i] as f64);
        }
        let next_idx = if total_p <= 1e-12 {
            rng.next_usize(n)
        } else {
            let mut r = rng.next_f64() * total_p;
            let mut chosen = n - 1;
            for i in 0..n {
                r -= (weights[i] as f64) * (min_d2[i] as f64);
                if r <= 0.0 {
                    chosen = i;
                    break;
                }
            }
            chosen
        };
        let c_new = points[next_idx];
        centers.push(c_new);
        for i in 0..n {
            let d2 = dist_sq(points[i], c_new);
            if d2 < min_d2[i] {
                min_d2[i] = d2;
            }
        }
    }

    let mut labels = vec![0usize; n];
    let mut sum_c = vec![[0.0f64; 3]; k];
    let mut sum_w = vec![0.0f64; k];

    for _ in 0..max_iters {
        let mut changed = false;
        for i in 0..n {
            let p = points[i];
            let mut best_c = 0;
            let mut best_d = dist_sq(p, centers[0]);
            for (c, &ctr) in centers.iter().enumerate().skip(1) {
                let d = dist_sq(p, ctr);
                if d < best_d {
                    best_d = d;
                    best_c = c;
                }
            }
            if labels[i] != best_c {
                labels[i] = best_c;
                changed = true;
            }
        }
        if !changed {
            break;
        }

        for c in 0..k {
            sum_c[c] = [0.0; 3];
            sum_w[c] = 0.0;
        }
        for i in 0..n {
            let c = labels[i];
            let w = weights[i] as f64;
            sum_w[c] += w;
            sum_c[c][0] += w * points[i][0] as f64;
            sum_c[c][1] += w * points[i][1] as f64;
            sum_c[c][2] += w * points[i][2] as f64;
        }
        for c in 0..k {
            if sum_w[c] > 1e-12 {
                centers[c] = [
                    (sum_c[c][0] / sum_w[c]) as f32,
                    (sum_c[c][1] / sum_w[c]) as f32,
                    (sum_c[c][2] / sum_w[c]) as f32,
                ];
            }
        }
    }

    (centers, labels)
}

#[allow(clippy::too_many_arguments)]
pub fn sample_colors(
    oklab: &[[f32; 3]],
    alpha: Option<&[f32]>,
    in_w: usize,
    in_h: usize,
    grid: &SamplingGrid,
    mode: SampleMode,
    max_k: usize,
    alpha_threshold: f32,
    repeat_x: bool,
    repeat_y: bool,
    seed: u64,
) -> (Vec<[f32; 3]>, Option<Vec<bool>>) {
    let out_w = grid.out_width;
    let out_h = grid.out_height;
    let n_out = out_w * out_h;

    if mode == SampleMode::Nearest {
        let mut sampled = vec![[0.0f32; 3]; n_out];
        let mut t_mask = alpha.map(|_| vec![false; n_out]);
        for idx in 0..n_out {
            let ix = if repeat_x {
                (grid.xs[idx].round() as isize).rem_euclid(in_w as isize) as usize
            } else {
                (grid.xs[idx].round() as isize).clamp(0, in_w as isize - 1) as usize
            };
            let iy = if repeat_y {
                (grid.ys[idx].round() as isize).rem_euclid(in_h as isize) as usize
            } else {
                (grid.ys[idx].round() as isize).clamp(0, in_h as isize - 1) as usize
            };
            let src_idx = iy * in_w + ix;
            if let (Some(a), Some(tm)) = (alpha, t_mask.as_mut()) {
                if a[src_idx] < alpha_threshold {
                    tm[idx] = true;
                    continue;
                }
            }
            sampled[idx] = oklab[src_idx];
        }
        return (sampled, t_mask);
    }

    let (x0, y0, x1, y1) = compute_dual_bounds(
        &grid.xs,
        &grid.ys,
        out_w,
        out_h,
        in_w,
        in_h,
        repeat_x,
        repeat_y,
    );
    let mean_info = grid.cell_info.iter().sum::<f64>() / (n_out.max(1) as f64) + 1e-8;
    const VAR_THRESHOLD: f64 = 0.0004;

    let sample_row = |i: usize| -> (Vec<[f32; 3]>, Vec<bool>) {
        let mut row_cols = vec![[0.0f32; 3]; out_w];
        let mut row_trans = vec![false; out_w];
        let mut rng = Rng::new(seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9)));

        let mut pts = Vec::with_capacity(64);
        let mut w_flat = Vec::with_capacity(64);

        for j in 0..out_w {
            let idx = i * out_w + j;
            let (ix0, ix1) = if repeat_x {
                let a = x0[idx].floor() as isize;
                let b = (x1[idx].ceil() as isize).clamp(a + 1, a + in_w as isize);
                (a, b)
            } else {
                let a = (x0[idx].floor() as isize).clamp(0, in_w as isize - 1);
                let b = (x1[idx].ceil() as isize).clamp(a + 1, in_w as isize);
                (a, b)
            };
            let (iy0, iy1) = if repeat_y {
                let a = y0[idx].floor() as isize;
                let b = (y1[idx].ceil() as isize).clamp(a + 1, a + in_h as isize);
                (a, b)
            } else {
                let a = (y0[idx].floor() as isize).clamp(0, in_h as isize - 1);
                let b = (y1[idx].ceil() as isize).clamp(a + 1, in_h as isize);
                (a, b)
            };

            let pw = (ix1 - ix0) as usize;
            let ph = (iy1 - iy0) as usize;

            if pw == 1 && ph == 1 {
                let sy = iy0.rem_euclid(in_h as isize) as usize;
                let sx = ix0.rem_euclid(in_w as isize) as usize;
                let s_idx = sy * in_w + sx;
                if let Some(a) = alpha {
                    if a[s_idx] < alpha_threshold {
                        row_trans[j] = true;
                        continue;
                    }
                }
                row_cols[j] = oklab[s_idx];
                continue;
            }

            let cx = grid.xs[idx];
            let cy = grid.ys[idx];
            let sigma_x = (0.35 * pw as f64).max(0.75);
            let sigma_y = (0.35 * ph as f64).max(0.75);
            let inv_2sx2 = -0.5 / (sigma_x * sigma_x);
            let inv_2sy2 = -0.5 / (sigma_y * sigma_y);

            pts.clear();
            w_flat.clear();

            let mut w_spatial_sum = 0.0f64;
            let mut w_alpha_sum = 0.0f64;

            for yy in iy0..iy1 {
                let dy = (yy as f64 + 0.5) - cy;
                let wy = (dy * dy * inv_2sy2).exp();
                let sy = if repeat_y {
                    yy.rem_euclid(in_h as isize) as usize
                } else {
                    yy as usize
                };
                let row_off = sy * in_w;
                for xx in ix0..ix1 {
                    let dx = (xx as f64 + 0.5) - cx;
                    let w = wy * (dx * dx * inv_2sx2).exp();
                    let sx = if repeat_x {
                        xx.rem_euclid(in_w as isize) as usize
                    } else {
                        xx as usize
                    };
                    let s_idx = row_off + sx;
                    w_spatial_sum += w;
                    if let Some(a_slice) = alpha {
                        let a = a_slice[s_idx] as f64;
                        w_alpha_sum += w * a;
                        let wa = (w * a) as f32;
                        if wa > 1e-6 {
                            pts.push(oklab[s_idx]);
                            w_flat.push(wa);
                        }
                    } else {
                        pts.push(oklab[s_idx]);
                        w_flat.push(w as f32);
                    }
                }
            }

            if alpha.is_some() {
                let cell_alpha = w_alpha_sum / (w_spatial_sum + 1e-12);
                if (cell_alpha as f32) < alpha_threshold || pts.is_empty() {
                    row_trans[j] = true;
                    continue;
                }
            }

            let mut mean = [0.0f64; 3];
            let mut w_sum = 0.0f64;
            for k in 0..pts.len() {
                let w = w_flat[k] as f64;
                w_sum += w;
                mean[0] += w * pts[k][0] as f64;
                mean[1] += w * pts[k][1] as f64;
                mean[2] += w * pts[k][2] as f64;
            }
            let inv_w = 1.0 / (w_sum + 1e-12);
            let mean_col = [
                (mean[0] * inv_w) as f32,
                (mean[1] * inv_w) as f32,
                (mean[2] * inv_w) as f32,
            ];

            if pts.len() <= 1 {
                row_cols[j] = mean_col;
                continue;
            }

            let mut var_sum = 0.0f64;
            for k in 0..pts.len() {
                var_sum += (w_flat[k] as f64) * (dist_sq(pts[k], mean_col) as f64);
            }
            let color_var = var_sum * inv_w;

            if color_var < VAR_THRESHOLD {
                row_cols[j] = mean_col;
                continue;
            }

            let info_ratio = grid.cell_info[idx] / mean_info;
            let spread_factor = (color_var / VAR_THRESHOLD).sqrt();
            let k_est = (1.0 + 0.8 * (spread_factor * info_ratio).ln_1p()).round() as usize;
            let k_cap = max_k.min((pts.len() as f64).sqrt() as usize).max(2);
            let k = k_est.clamp(2, k_cap);

            let (centers, labels) = weighted_kmeans_pp(&pts, &w_flat, k, &mut rng, 10);
            let mut cluster_w = vec![0.0f64; centers.len()];
            for (p_i, &c) in labels.iter().enumerate() {
                cluster_w[c] += w_flat[p_i] as f64;
            }
            let mut best_c = 0;
            let mut best_w = cluster_w[0];
            for (c, &cw) in cluster_w.iter().enumerate().skip(1) {
                if cw > best_w {
                    best_w = cw;
                    best_c = c;
                }
            }
            row_cols[j] = centers[best_c];
        }

        (row_cols, row_trans)
    };

    #[cfg(feature = "rayon")]
    let rows: Vec<(Vec<[f32; 3]>, Vec<bool>)> = (0..out_h).into_par_iter().map(sample_row).collect();
    #[cfg(not(feature = "rayon"))]
    let rows: Vec<(Vec<[f32; 3]>, Vec<bool>)> = (0..out_h).map(sample_row).collect();

    let mut sampled = Vec::with_capacity(n_out);
    let mut t_mask = alpha.map(|_| Vec::with_capacity(n_out));
    for (rc, rt) in rows {
        sampled.extend(rc);
        if let Some(tm) = t_mask.as_mut() {
            tm.extend(rt);
        }
    }
    (sampled, t_mask)
}

/// Restore OKLch chroma lost during k-means averaging (gamut-safe along constant L, h).
pub fn restore_palette_chroma(
    centers: &mut [[f32; 3]],
    pts: &[[f32; 3]],
    labels: &[usize],
    strength: f32,
    percentile: f32,
) {
    if strength <= 0.0 || centers.is_empty() {
        return;
    }

    let k = centers.len();
    let mut cluster_chromas: Vec<Vec<f32>> = vec![Vec::new(); k];
    for (i, &c) in labels.iter().enumerate() {
        if c < k {
            cluster_chromas[c].push(pts[i][1].hypot(pts[i][2]));
        }
    }

    let pct = (percentile / 100.0).clamp(0.0, 1.0);
    for c in 0..k {
        let mut lch = oklab_to_oklch(centers[c]);
        let lo_c = lch[1];
        if lo_c < 1e-3 || cluster_chromas[c].is_empty() {
            continue;
        }
        let chromas = &mut cluster_chromas[c];
        chromas.sort_unstable_by(|a, b| a.total_cmp(b));
        let idx = ((chromas.len() - 1) as f32 * pct).round() as usize;
        let ref_c = chromas[idx];
        if ref_c <= lo_c {
            continue;
        }
        let target_c = lo_c + strength * (ref_c - lo_c);
        lch[1] = target_c;
        let cand = oklch_to_oklab(lch);
        if oklab_in_srgb_gamut(cand) {
            centers[c] = cand;
        } else {
            let mut low = lo_c;
            let mut high = target_c;
            for _ in 0..10 {
                let mid = 0.5 * (low + high);
                lch[1] = mid;
                if oklab_in_srgb_gamut(oklch_to_oklab(lch)) {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            lch[1] = low;
            centers[c] = oklch_to_oklab(lch);
        }
    }
}

pub struct QuantizedResult {
    pub rgb: Vec<[u8; 3]>,
    pub palette: Option<Vec<[u8; 3]>>,
    pub indices: Option<Vec<u8>>,
}

/// Quantize sampled OKLab colors into `palette_size` colors (index 0 = transparent if `transparent_mask` is Some).
pub fn quantize_palette(
    oklab: &[[f32; 3]],
    palette_size: usize,
    transparent_mask: Option<&[bool]>,
    chroma_restore: f32,
    chroma_percentile: f32,
    seed: u64,
) -> QuantizedResult {
    let n = oklab.len();
    if palette_size == 0 {
        let rgb = oklab.iter().map(|&c| oklab_to_u8_rgb(c)).collect();
        return QuantizedResult {
            rgb,
            palette: None,
            indices: None,
        };
    }

    let mut rng = Rng::new(seed);

    if let Some(t_mask) = transparent_mask {
        let k_opaque = palette_size.saturating_sub(1);
        let mut opaque_pts = Vec::new();
        let mut opaque_pos = Vec::new();
        for i in 0..n {
            if !t_mask[i] {
                opaque_pts.push(oklab[i]);
                opaque_pos.push(i);
            }
        }

        let mut rgb = vec![[0u8; 3]; n];
        let mut indices = vec![0u8; n];
        if opaque_pts.is_empty() || k_opaque == 0 {
            return QuantizedResult {
                rgb,
                palette: Some(vec![[0u8; 3]; palette_size.max(1)]),
                indices: Some(indices),
            };
        }

        let weights = vec![1.0f32; opaque_pts.len()];
        let (mut centers, labels) =
            weighted_kmeans_pp(&opaque_pts, &weights, k_opaque, &mut rng, 30);
        if chroma_restore > 0.0 {
            restore_palette_chroma(
                &mut centers,
                &opaque_pts,
                &labels,
                chroma_restore,
                chroma_percentile,
            );
        }

        let mut palette = Vec::with_capacity(centers.len() + 1);
        palette.push([0, 0, 0]); // Index 0 = transparent
        for c in &centers {
            palette.push(oklab_to_u8_rgb(*c));
        }

        for (p_i, &orig_i) in opaque_pos.iter().enumerate() {
            let idx = (labels[p_i] + 1).min(255) as u8;
            indices[orig_i] = idx;
            rgb[orig_i] = palette[idx as usize];
        }

        return QuantizedResult {
            rgb,
            palette: Some(palette),
            indices: Some(indices),
        };
    }

    let weights = vec![1.0f32; n];
    let (mut centers, labels) = weighted_kmeans_pp(oklab, &weights, palette_size, &mut rng, 30);
    if chroma_restore > 0.0 {
        restore_palette_chroma(&mut centers, oklab, &labels, chroma_restore, chroma_percentile);
    }

    let palette: Vec<[u8; 3]> = centers.iter().map(|&c| oklab_to_u8_rgb(c)).collect();
    let mut rgb = Vec::with_capacity(n);
    let mut indices = Vec::with_capacity(n);
    for &l in &labels {
        rgb.push(palette[l]);
        indices.push(l.min(255) as u8);
    }

    QuantizedResult {
        rgb,
        palette: Some(palette),
        indices: Some(indices),
    }
}
