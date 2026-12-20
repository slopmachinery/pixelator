"""3D adaptive sampling grid relaxation via spatiotemporal information repulsion."""

from __future__ import annotations

import numpy as np
from tqdm import tqdm

from pixelator.grid import _periodic_delta, _split_periodic_1d


def build_integral_volume(arr: np.ndarray) -> np.ndarray:
    """Build 3D summed-area volume of shape (T+1, H+1, W+1) in float64."""
    T, H, W = arr.shape
    sat = np.zeros((T + 1, H + 1, W + 1), dtype=np.float64)
    sat[1:, 1:, 1:] = (
        arr.astype(np.float64, copy=False)
        .cumsum(axis=0)
        .cumsum(axis=1)
        .cumsum(axis=2)
    )
    return sat


def query_box_sums_3d(
    sat: np.ndarray,
    t0: np.ndarray,
    y0: np.ndarray,
    x0: np.ndarray,
    t1: np.ndarray,
    y1: np.ndarray,
    x1: np.ndarray,
    *,
    repeat_t: bool = False,
    repeat_y: bool = False,
    repeat_x: bool = False,
) -> np.ndarray:
    """Query exact 3D box sums [t0, t1) x [y0, y1) x [x0, x1) from 3D SAT."""
    T = sat.shape[0] - 1
    H = sat.shape[1] - 1
    W = sat.shape[2] - 1

    t_segs = _split_periodic_1d(
        np.floor(t0).astype(np.int64), np.ceil(t1).astype(np.int64), T, repeat_t
    )
    y_segs = _split_periodic_1d(
        np.floor(y0).astype(np.int64), np.ceil(y1).astype(np.int64), H, repeat_y
    )
    x_segs = _split_periodic_1d(
        np.floor(x0).astype(np.int64), np.ceil(x1).astype(np.int64), W, repeat_x
    )

    total = np.zeros(t0.shape, dtype=np.float64)
    for it0, it1 in t_segs:
        for iy0, iy1 in y_segs:
            for ix0, ix1 in x_segs:
                total += (
                    sat[it1, iy1, ix1]
                    - sat[it0, iy1, ix1]
                    - sat[it1, iy0, ix1]
                    - sat[it1, iy1, ix0]
                    + sat[it0, iy0, ix1]
                    + sat[it0, iy1, ix0]
                    + sat[it1, iy0, ix0]
                    - sat[it0, iy0, ix0]
                )
    return total


def _axis_dual_bounds(
    coords: np.ndarray,
    axis: int,
    size: int,
    repeat: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute dual cell bounds [c0, c1] along one axis of a 3D grid."""
    n = coords.shape[axis]
    c0 = np.empty_like(coords)
    c1 = np.empty_like(coords)

    if n == 1:
        if repeat:
            c0[:] = coords - 0.5 * size
            c1[:] = coords + 0.5 * size
        else:
            c0[:] = 0.0
            c1[:] = float(size)
        return c0, c1

    s_lo = [slice(None)] * 3
    s_hi = [slice(None)] * 3
    s_lo[axis] = slice(0, -1)
    s_hi[axis] = slice(1, None)
    mid = 0.5 * (coords[tuple(s_lo)] + coords[tuple(s_hi)])

    c0[tuple(s_hi)] = mid
    c1[tuple(s_lo)] = mid

    s_first = [slice(None)] * 3
    s_last = [slice(None)] * 3
    s_first[axis] = 0
    s_last[axis] = -1

    if repeat:
        seam = 0.5 * ((coords[tuple(s_last)] - size) + coords[tuple(s_first)])
        c0[tuple(s_first)] = seam
        c1[tuple(s_last)] = seam + size
    else:
        c0[tuple(s_first)] = 0.0
        c1[tuple(s_last)] = float(size)

    return c0, c1


def compute_dual_bounds_3d(
    ts: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    depth: int,
    height: int,
    width: int,
    *,
    repeat_t: bool = False,
    repeat_y: bool = False,
    repeat_x: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute 3D dual cell bounds (t0, y0, x0, t1, y1, x1)."""
    t0, t1 = _axis_dual_bounds(ts, 0, depth, repeat_t)
    y0, y1 = _axis_dual_bounds(ys, 1, height, repeat_y)
    x0, x1 = _axis_dual_bounds(xs, 2, width, repeat_x)
    return t0, y0, x0, t1, y1, x1


def _enforce_monotonic_axis(
    coords: np.ndarray,
    axis: int,
    size: int,
    min_gap: float,
    repeat: bool,
) -> None:
    """In-place strict monotonicity enforcement along `axis` to prevent folding."""
    n = coords.shape[axis]
    if n <= 1:
        return

    # Forward sweep
    for k in range(1, n):
        cur = [slice(None)] * 3
        prev = [slice(None)] * 3
        cur[axis] = k
        prev[axis] = k - 1
        coords[tuple(cur)] = np.maximum(
            coords[tuple(cur)], coords[tuple(prev)] + min_gap
        )

    # Upper / seam bound
    first = [slice(None)] * 3
    last = [slice(None)] * 3
    first[axis] = 0
    last[axis] = n - 1
    if repeat:
        coords[tuple(last)] = np.minimum(
            coords[tuple(last)], coords[tuple(first)] + size - min_gap
        )
    else:
        coords[tuple(last)] = np.minimum(coords[tuple(last)], size - 0.5)

    # Backward sweep
    for k in range(n - 2, -1, -1):
        cur = [slice(None)] * 3
        nxt = [slice(None)] * 3
        cur[axis] = k
        nxt[axis] = k + 1
        coords[tuple(cur)] = np.minimum(
            coords[tuple(cur)], coords[tuple(nxt)] - min_gap
        )


def _exaggeration_params(
    exaggeration: float,
    strength: float,
) -> tuple[float, float, float, float, tuple[int, ...]]:
    """Compute (gap_ratio, eff_strength, max_step_ratio, long_range_weight, strides)."""
    if exaggeration <= 0.0:
        return 0.25, 0.0, 0.0, 0.0, (1,)
    if exaggeration > 1.0:
        gap_ratio = max(0.08, 0.25 / (exaggeration**0.5))
        eff_strength = strength * (exaggeration**0.5)
        max_step_ratio = min(0.6, 0.25 * (exaggeration**0.5))
        long_range_weight = min(1.5, 0.45 * (exaggeration - 1.0))
        strides: tuple[int, ...] = (1, 2, 4, 8)
        return gap_ratio, eff_strength, max_step_ratio, long_range_weight, strides
    return 0.25, strength * exaggeration, 0.25, 0.0, (1,)


def relax_sampling_grid_3d(
    info_vol: np.ndarray,
    out_frames: int,
    out_height: int,
    out_width: int,
    *,
    max_iters: int = 30,
    strength: float = 0.35,
    smoothness: float = 0.15,
    exaggeration: float = 1.0,
    time_exaggeration: float = 0.0,
    repeat_t: bool = False,
    repeat_y: bool = False,
    repeat_x: bool = False,
    tol: float = 0.05,
    show_progress: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Iteratively relax a 3D (T, H, W) sampling grid via information repulsion.

    `time_exaggeration` independently controls the temporal axis exaggeration
    (default: 0.0 = uniform time sampling).

    Returns:
        ts, ys, xs: (out_frames, out_height, out_width) float64 coordinates
        cell_info: (out_frames, out_height, out_width) float64 final cell info sums
    """
    T_in, H_in, W_in = info_vol.shape
    sat = build_integral_volume(info_vol)

    step_t = T_in / out_frames
    step_y = H_in / out_height
    step_x = W_in / out_width

    init_t = (np.arange(out_frames, dtype=np.float64) + 0.5) * step_t
    init_y = (np.arange(out_height, dtype=np.float64) + 0.5) * step_y
    init_x = (np.arange(out_width, dtype=np.float64) + 0.5) * step_x
    ts, ys, xs = np.meshgrid(init_t, init_y, init_x, indexing="ij")

    e_s = exaggeration
    e_t = time_exaggeration

    if e_s <= 0.0 and e_t <= 0.0:
        t0, y0, x0, t1, y1, x1 = compute_dual_bounds_3d(
            ts, ys, xs, T_in, H_in, W_in,
            repeat_t=repeat_t, repeat_y=repeat_y, repeat_x=repeat_x,
        )
        cell_info = query_box_sums_3d(
            sat, t0, y0, x0, t1, y1, x1,
            repeat_t=repeat_t, repeat_y=repeat_y, repeat_x=repeat_x,
        )
        return ts, ys, xs, cell_info

    gap_s, eff_s, max_step_s, lr_s, strides_s = _exaggeration_params(e_s, strength)
    gap_t, eff_t, max_step_t, lr_t, strides_t = _exaggeration_params(e_t, strength)

    min_gap_t = max(0.25, step_t * gap_t)
    min_gap_y = max(0.5, step_y * gap_s)
    min_gap_x = max(0.5, step_x * gap_s)

    # Relative temporal contrast exponent when e_t differs from info_vol's e_s
    t_gamma = (e_t / e_s) if (e_s > 0.0 and e_t > 0.0 and e_t != e_s) else 1.0

    dims = (out_frames, out_height, out_width)
    in_sizes = (float(T_in), float(H_in), float(W_in))
    repeats = (repeat_t, repeat_y, repeat_x)

    cell_info = np.ones(dims, dtype=np.float64)
    pbar = tqdm(
        range(max_iters),
        desc="Relaxing 3D sampling grid",
        disable=not show_progress,
        leave=False,
    )

    for it in pbar:
        t0, y0, x0, t1, y1, x1 = compute_dual_bounds_3d(
            ts, ys, xs, T_in, H_in, W_in,
            repeat_t=repeat_t, repeat_y=repeat_y, repeat_x=repeat_x,
        )
        cell_info = query_box_sums_3d(
            sat, t0, y0, x0, t1, y1, x1,
            repeat_t=repeat_t, repeat_y=repeat_y, repeat_x=repeat_x,
        )

        mean_info = float(np.mean(cell_info)) + 1e-8
        pressure_s = (mean_info - cell_info) / (mean_info + cell_info + 1e-8)

        if t_gamma != 1.0:
            c_norm = np.maximum(cell_info / mean_info, 1e-6)
            c_t = np.power(c_norm, min(t_gamma, 6.0))
            mean_t = float(np.mean(c_t)) + 1e-8
            pressure_t = (mean_t - c_t) / (mean_t + c_t + 1e-8)
        else:
            pressure_t = pressure_s

        ft = np.zeros_like(ts)
        fy = np.zeros_like(ys)
        fx = np.zeros_like(xs)

        axis_configs = (
            (0, e_t, strides_t, lr_t, pressure_t),
            (1, e_s, strides_s, lr_s, pressure_s),
            (2, e_s, strides_s, lr_s, pressure_s),
        )

        for axis, e_ax, ax_strides, lr_ax, press in axis_configs:
            if e_ax <= 0.0:
                continue
            n_ax = dims[axis]
            rep_ax = repeats[axis]
            for stride in ax_strides:
                w_s = 1.0 if stride == 1 else lr_ax / float(stride**0.5)
                if rep_ax:
                    if n_ax <= 2 * stride:
                        continue
                    dt = _periodic_delta(
                        np.roll(ts, -stride, axis=axis) - ts, in_sizes[0], repeat_t
                    )
                    dy = _periodic_delta(
                        np.roll(ys, -stride, axis=axis) - ys, in_sizes[1], repeat_y
                    )
                    dx = _periodic_delta(
                        np.roll(xs, -stride, axis=axis) - xs, in_sizes[2], repeat_x
                    )
                    dist = np.sqrt(dt * dt + dy * dy + dx * dx) + 1e-8
                    ut, uy, ux = dt / dist, dy / dist, dx / dist
                    dp = w_s * (press - np.roll(press, -stride, axis=axis))
                    if e_t > 0.0:
                        ft += dp * ut + np.roll(dp * ut, stride, axis=axis)
                    if e_s > 0.0:
                        fy += dp * uy + np.roll(dp * uy, stride, axis=axis)
                        fx += dp * ux + np.roll(dp * ux, stride, axis=axis)
                elif n_ax > stride:
                    s_lo = [slice(None)] * 3
                    s_hi = [slice(None)] * 3
                    s_lo[axis] = slice(0, -stride)
                    s_hi[axis] = slice(stride, None)
                    t_lo, t_hi = tuple(s_lo), tuple(s_hi)

                    dt = _periodic_delta(ts[t_hi] - ts[t_lo], in_sizes[0], repeat_t)
                    dy = _periodic_delta(ys[t_hi] - ys[t_lo], in_sizes[1], repeat_y)
                    dx = _periodic_delta(xs[t_hi] - xs[t_lo], in_sizes[2], repeat_x)
                    dist = np.sqrt(dt * dt + dy * dy + dx * dx) + 1e-8
                    ut, uy, ux = dt / dist, dy / dist, dx / dist
                    dp = w_s * (press[t_lo] - press[t_hi])
                    if e_t > 0.0:
                        ft[t_hi] += dp * ut
                        ft[t_lo] += dp * ut
                    if e_s > 0.0:
                        fy[t_hi] += dp * uy
                        fx[t_hi] += dp * ux
                        fy[t_lo] += dp * uy
                        fx[t_lo] += dp * ux

        # 3D Laplacian regularization
        if smoothness > 0.0:
            sum_dt = np.zeros_like(ts)
            sum_dy = np.zeros_like(ys)
            sum_dx = np.zeros_like(xs)
            cnt = np.zeros_like(ts)

            for axis in range(3):
                n_ax = dims[axis]
                if n_ax <= 1:
                    continue
                if repeats[axis]:
                    for shift in (1, -1):
                        sum_dt += _periodic_delta(
                            np.roll(ts, shift, axis=axis) - ts, in_sizes[0], repeat_t
                        )
                        sum_dy += _periodic_delta(
                            np.roll(ys, shift, axis=axis) - ys, in_sizes[1], repeat_y
                        )
                        sum_dx += _periodic_delta(
                            np.roll(xs, shift, axis=axis) - xs, in_sizes[2], repeat_x
                        )
                    cnt += 2.0
                else:
                    s_lo = [slice(None)] * 3
                    s_hi = [slice(None)] * 3
                    s_lo[axis] = slice(0, -1)
                    s_hi[axis] = slice(1, None)
                    t_lo, t_hi = tuple(s_lo), tuple(s_hi)

                    dt = _periodic_delta(ts[t_hi] - ts[t_lo], in_sizes[0], repeat_t)
                    dy = _periodic_delta(ys[t_hi] - ys[t_lo], in_sizes[1], repeat_y)
                    dx = _periodic_delta(xs[t_hi] - xs[t_lo], in_sizes[2], repeat_x)
                    sum_dt[t_lo] += dt
                    sum_dy[t_lo] += dy
                    sum_dx[t_lo] += dx
                    cnt[t_lo] += 1.0
                    sum_dt[t_hi] -= dt
                    sum_dy[t_hi] -= dy
                    sum_dx[t_hi] -= dx
                    cnt[t_hi] += 1.0

            valid = cnt > 0
            lap_t = np.zeros_like(ts)
            lap_y = np.zeros_like(ys)
            lap_x = np.zeros_like(xs)
            lap_t[valid] = sum_dt[valid] / cnt[valid]
            lap_y[valid] = sum_dy[valid] / cnt[valid]
            lap_x[valid] = sum_dx[valid] / cnt[valid]
        else:
            lap_t = 0.0
            lap_y = 0.0
            lap_x = 0.0

        decay = 0.96**it
        if e_t > 0.0:
            move_t = np.clip(
                decay * (eff_t * 0.3 * step_t * ft + smoothness * lap_t),
                -max_step_t * step_t,
                max_step_t * step_t,
            )
            new_ts = ts + move_t if repeat_t else np.clip(ts + move_t, 0.5, T_in - 0.5)
            _enforce_monotonic_axis(new_ts, 0, T_in, min_gap_t, repeat_t)
        else:
            new_ts = ts

        if e_s > 0.0:
            move_y = np.clip(
                decay * (eff_s * 0.3 * step_y * fy + smoothness * lap_y),
                -max_step_s * step_y,
                max_step_s * step_y,
            )
            move_x = np.clip(
                decay * (eff_s * 0.3 * step_x * fx + smoothness * lap_x),
                -max_step_s * step_x,
                max_step_s * step_x,
            )
            new_ys = ys + move_y if repeat_y else np.clip(ys + move_y, 0.5, H_in - 0.5)
            new_xs = xs + move_x if repeat_x else np.clip(xs + move_x, 0.5, W_in - 0.5)
            _enforce_monotonic_axis(new_ys, 1, H_in, min_gap_y, repeat_y)
            _enforce_monotonic_axis(new_xs, 2, W_in, min_gap_x, repeat_x)
        else:
            new_ys = ys
            new_xs = xs

        max_shift = float(
            max(
                np.max(np.abs(new_ts - ts)),
                np.max(np.abs(new_ys - ys)),
                np.max(np.abs(new_xs - xs)),
            )
        )
        ts, ys, xs = new_ts, new_ys, new_xs

        pbar.set_postfix(shift=f"{max_shift:.3f}")
        if max_shift < tol:
            break

    t0, y0, x0, t1, y1, x1 = compute_dual_bounds_3d(
        ts, ys, xs, T_in, H_in, W_in,
        repeat_t=repeat_t, repeat_y=repeat_y, repeat_x=repeat_x,
    )
    cell_info = query_box_sums_3d(
        sat, t0, y0, x0, t1, y1, x1,
        repeat_t=repeat_t, repeat_y=repeat_y, repeat_x=repeat_x,
    )
    return ts, ys, xs, cell_info
