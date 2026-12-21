// WGSL compute shader for per-cell distance-weighted k-means++ and nearest color sampling.

struct SampleParams {
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    mode: u32,            // 0 = kmeans, 1 = nearest
    max_k: u32,
    has_alpha: u32,
    repeat_x: u32,
    repeat_y: u32,
    seed: u32,
    alpha_threshold: f32,
    mean_info: f32,
};

struct CellMeta {
    cx: f32,
    cy: f32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    cell_info: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> params: SampleParams;
@group(0) @binding(1) var<storage, read> oklab_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> cells: array<CellMeta>;
@group(0) @binding(3) var<storage, read_write> sampled_out: array<vec4<f32>>;

fn pcg_next(state: ptr<function, u32>) -> u32 {
    let old = *state;
    *state = old * 747796405u + 2891336453u;
    let word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand_f32(state: ptr<function, u32>) -> f32 {
    return f32(pcg_next(state)) * (1.0 / 4294967296.0);
}

fn wrap_or_clamp(idx: i32, len: i32, repeat: u32) -> u32 {
    if (repeat != 0u) {
        let m = idx % len;
        return u32(select(m, m + len, m < 0));
    }
    return u32(clamp(idx, 0, len - 1));
}

fn dist_sq(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let d = a - b;
    return dot(d, d);
}

@compute @workgroup_size(16, 16)
fn sample_colors_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.out_w || gid.y >= params.out_h) {
        return;
    }
    let out_idx = gid.y * params.out_w + gid.x;
    let cell = cells[out_idx];
    let iw = i32(params.in_w);
    let ih = i32(params.in_h);

    // Nearest mode
    if (params.mode == 1u) {
        let sx = wrap_or_clamp(i32(round(cell.cx)), iw, params.repeat_x);
        let sy = wrap_or_clamp(i32(round(cell.cy)), ih, params.repeat_y);
        let p = oklab_in[sy * params.in_w + sx];
        if (params.has_alpha != 0u && p.w < params.alpha_threshold) {
            sampled_out[out_idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        } else {
            sampled_out[out_idx] = vec4<f32>(p.xyz, 1.0);
        }
        return;
    }

    // Dual cell integer bounds
    var ix0: i32;
    var ix1: i32;
    if (params.repeat_x != 0u) {
        ix0 = i32(floor(cell.x0));
        ix1 = clamp(i32(ceil(cell.x1)), ix0 + 1, ix0 + iw);
    } else {
        ix0 = clamp(i32(floor(cell.x0)), 0, iw - 1);
        ix1 = clamp(i32(ceil(cell.x1)), ix0 + 1, iw);
    }

    var iy0: i32;
    var iy1: i32;
    if (params.repeat_y != 0u) {
        iy0 = i32(floor(cell.y0));
        iy1 = clamp(i32(ceil(cell.y1)), iy0 + 1, iy0 + ih);
    } else {
        iy0 = clamp(i32(floor(cell.y0)), 0, ih - 1);
        iy1 = clamp(i32(ceil(cell.y1)), iy0 + 1, ih);
    }

    let pw = ix1 - ix0;
    let ph = iy1 - iy0;

    if (pw == 1 && ph == 1) {
        let sx = wrap_or_clamp(ix0, iw, params.repeat_x);
        let sy = wrap_or_clamp(iy0, ih, params.repeat_y);
        let p = oklab_in[sy * params.in_w + sx];
        if (params.has_alpha != 0u && p.w < params.alpha_threshold) {
            sampled_out[out_idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        } else {
            sampled_out[out_idx] = vec4<f32>(p.xyz, 1.0);
        }
        return;
    }

    let sigma_x = max(0.75, 0.35 * f32(pw));
    let sigma_y = max(0.75, 0.35 * f32(ph));
    let inv_2sx2 = -0.5 / (sigma_x * sigma_x);
    let inv_2sy2 = -0.5 / (sigma_y * sigma_y);

    // Stride if patch exceeds 64 pixels so private array fits in GPU registers
    let stride_x = max(1, (pw + 7) / 8);
    let stride_y = max(1, (ph + 7) / 8);

    var pts: array<vec3<f32>, 64>;
    var ws: array<f32, 64>;
    var count: u32 = 0u;
    var w_spatial_sum: f32 = 0.0;
    var w_alpha_sum: f32 = 0.0;

    for (var yy = iy0; yy < iy1; yy = yy + stride_y) {
        let dy = (f32(yy) + 0.5) - cell.cy;
        let wy = exp(dy * dy * inv_2sy2);
        let sy = wrap_or_clamp(yy, ih, params.repeat_y);
        let row_off = sy * params.in_w;
        for (var xx = ix0; xx < ix1; xx = xx + stride_x) {
            if (count >= 64u) {
                break;
            }
            let dx = (f32(xx) + 0.5) - cell.cx;
            let w = wy * exp(dx * dx * inv_2sx2);
            let sx = wrap_or_clamp(xx, iw, params.repeat_x);
            let p = oklab_in[row_off + sx];
            w_spatial_sum = w_spatial_sum + w;
            if (params.has_alpha != 0u) {
                w_alpha_sum = w_alpha_sum + w * p.w;
                let wa = w * p.w;
                if (wa > 1e-6) {
                    pts[count] = p.xyz;
                    ws[count] = wa;
                    count = count + 1u;
                }
            } else {
                pts[count] = p.xyz;
                ws[count] = w;
                count = count + 1u;
            }
        }
    }

    if (params.has_alpha != 0u) {
        let cell_alpha = w_alpha_sum / (w_spatial_sum + 1e-12);
        if (cell_alpha < params.alpha_threshold || count == 0u) {
            sampled_out[out_idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            return;
        }
    }

    if (count == 0u) {
        sampled_out[out_idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }

    var mean_col = vec3<f32>(0.0);
    var w_sum: f32 = 0.0;
    for (var i = 0u; i < count; i = i + 1u) {
        mean_col = mean_col + pts[i] * ws[i];
        w_sum = w_sum + ws[i];
    }
    let inv_w = 1.0 / (w_sum + 1e-12);
    mean_col = mean_col * inv_w;

    if (count <= 1u) {
        sampled_out[out_idx] = vec4<f32>(mean_col, 1.0);
        return;
    }

    var var_sum: f32 = 0.0;
    for (var i = 0u; i < count; i = i + 1u) {
        var_sum = var_sum + ws[i] * dist_sq(pts[i], mean_col);
    }
    let color_var = var_sum * inv_w;

    let var_threshold: f32 = 0.0004;
    if (color_var < var_threshold) {
        sampled_out[out_idx] = vec4<f32>(mean_col, 1.0);
        return;
    }

    // Adaptive k in [2, min(max_k, 6, sqrt(count))]
    let info_ratio = cell.cell_info / max(params.mean_info, 1e-8);
    let spread_factor = sqrt(color_var / var_threshold);
    let k_est = u32(round(1.0 + 0.8 * log(1.0 + spread_factor * info_ratio)));
    let k_cap = max(2u, min(min(params.max_k, 6u), u32(sqrt(f32(count)))));
    let k = clamp(k_est, 2u, k_cap);

    // Weighted k-means++ in registers
    var rng_state = params.seed ^ (out_idx * 2654435761u) ^ 0x9E3779B9u;
    var centers: array<vec3<f32>, 6>;
    var min_d2: array<f32, 64>;

    // First center weighted by ws
    var r0 = rand_f32(&rng_state) * w_sum;
    var first_idx = count - 1u;
    for (var i = 0u; i < count; i = i + 1u) {
        r0 = r0 - ws[i];
        if (r0 <= 0.0) {
            first_idx = i;
            break;
        }
    }
    centers[0] = pts[first_idx];
    for (var i = 0u; i < count; i = i + 1u) {
        min_d2[i] = dist_sq(pts[i], centers[0]);
    }

    for (var c = 1u; c < k; c = c + 1u) {
        var total_p: f32 = 0.0;
        for (var i = 0u; i < count; i = i + 1u) {
            total_p = total_p + ws[i] * min_d2[i];
        }
        var chosen = pcg_next(&rng_state) % count;
        if (total_p > 1e-12) {
            var r = rand_f32(&rng_state) * total_p;
            chosen = count - 1u;
            for (var i = 0u; i < count; i = i + 1u) {
                r = r - ws[i] * min_d2[i];
                if (r <= 0.0) {
                    chosen = i;
                    break;
                }
            }
        }
        centers[c] = pts[chosen];
        for (var i = 0u; i < count; i = i + 1u) {
            let d2 = dist_sq(pts[i], centers[c]);
            if (d2 < min_d2[i]) {
                min_d2[i] = d2;
            }
        }
    }

    var labels: array<u32, 64>;
    for (var iter = 0u; iter < 8u; iter = iter + 1u) {
        var changed = false;
        for (var i = 0u; i < count; i = i + 1u) {
            var best_c = 0u;
            var best_d = dist_sq(pts[i], centers[0]);
            for (var c = 1u; c < k; c = c + 1u) {
                let d = dist_sq(pts[i], centers[c]);
                if (d < best_d) {
                    best_d = d;
                    best_c = c;
                }
            }
            if (labels[i] != best_c || iter == 0u) {
                labels[i] = best_c;
                changed = true;
            }
        }
        if (!changed) {
            break;
        }
        var sum_c: array<vec3<f32>, 6>;
        var sum_w: array<f32, 6>;
        for (var c = 0u; c < k; c = c + 1u) {
            sum_c[c] = vec3<f32>(0.0);
            sum_w[c] = 0.0;
        }
        for (var i = 0u; i < count; i = i + 1u) {
            let c = labels[i];
            sum_c[c] = sum_c[c] + pts[i] * ws[i];
            sum_w[c] = sum_w[c] + ws[i];
        }
        for (var c = 0u; c < k; c = c + 1u) {
            if (sum_w[c] > 1e-12) {
                centers[c] = sum_c[c] / sum_w[c];
            }
        }
    }

    // Pick cluster with largest distance-weighted support
    var cw: array<f32, 6>;
    for (var c = 0u; c < k; c = c + 1u) {
        cw[c] = 0.0;
    }
    for (var i = 0u; i < count; i = i + 1u) {
        let c = labels[i];
        cw[c] = cw[c] + ws[i];
    }
    var best_c = 0u;
    var best_w = cw[0];
    for (var c = 1u; c < k; c = c + 1u) {
        if (cw[c] > best_w) {
            best_w = cw[c];
            best_c = c;
        }
    }

    sampled_out[out_idx] = vec4<f32>(centers[best_c], 1.0);
}
