"""Adaptive sampling grid relaxation via information-based repulsion."""

from __future__ import annotations

import numpy as np
from tqdm import tqdm


def build_integral_image(arr: np.ndarray) -> np.ndarray:
    """Build 2D summed-area table of shape (H + 1, W + 1) in float64."""
    H, W = arr.shape
    sat = np.zeros((H + 1, W + 1), dtype=np.float64)
    sat[1:, 1:] = arr.astype(np.float64, copy=False).cumsum(axis=0).cumsum(axis=1)
    return sat


def _split_periodic_1d(
    a: np.ndarray,
    b: np.ndarray,
    size: int,
    repeat: bool,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Convert integer intervals [a, b) into 1 or 2 non-wrapped intervals in [0, size]."""
    if not repeat:
        ia = np.clip(a, 0, size - 1)
        ib = np.clip(b, ia + 1, size)
        return [(ia, ib)]

    length = np.clip(b - a, 1, size)
    ia = a % size
    ib = ia + length
    if not np.any(ib > size):
        return [(ia, ib)]

    # Split into [ia, min(ib, size)) and [0, max(0, ib - size))
    first_b = np.minimum(ib, size)
    second_b = np.maximum(ib - size, 0)
    zeros = np.zeros_like(ia)
    return [(ia, first_b), (zeros, second_b)]


def query_box_sums(
    sat: np.ndarray,
    x0: np.ndarray,
    y0: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
    *,
    repeat_x: bool = False,
    repeat_y: bool = False,
) -> np.ndarray:
    """Query exact box sums [x0, x1) x [y0, y1) from SAT (supports periodic wrap)."""
    H = sat.shape[0] - 1
    W = sat.shape[1] - 1

    ax = np.floor(x0).astype(np.int64)
    bx = np.ceil(x1).astype(np.int64)
    ay = np.floor(y0).astype(np.int64)
    by = np.ceil(y1).astype(np.int64)

    x_segs = _split_periodic_1d(ax, bx, W, repeat_x)
    y_segs = _split_periodic_1d(ay, by, H, repeat_y)

    total = np.zeros(x0.shape, dtype=np.float64)
    for iy0, iy1 in y_segs:
        for ix0, ix1 in x_segs:
            total += sat[iy1, ix1] - sat[iy0, ix1] - sat[iy1, ix0] + sat[iy0, ix0]
    return total


def compute_dual_bounds(
    xs: np.ndarray,
    ys: np.ndarray,
    width: int,
    height: int,
    *,
    repeat_x: bool = False,
    repeat_y: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute dual cell bounding boxes [x0, x1] x [y0, y1] for each grid point."""
    H_out, W_out = xs.shape

    x0 = np.empty_like(xs)
    x1 = np.empty_like(xs)
    y0 = np.empty_like(ys)
    y1 = np.empty_like(ys)

    if W_out == 1:
        if repeat_x:
            x0[:, 0] = xs[:, 0] - 0.5 * width
            x1[:, 0] = xs[:, 0] + 0.5 * width
        else:
            x0[:, 0] = 0.0
            x1[:, 0] = float(width)
    else:
        mid_x = 0.5 * (xs[:, :-1] + xs[:, 1:])
        x0[:, 1:] = mid_x
        x1[:, :-1] = mid_x
        if repeat_x:
            seam_l = 0.5 * ((xs[:, -1] - width) + xs[:, 0])
            x0[:, 0] = seam_l
            x1[:, -1] = seam_l + width
        else:
            x0[:, 0] = 0.0
            x1[:, -1] = float(width)

    if H_out == 1:
        if repeat_y:
            y0[0, :] = ys[0, :] - 0.5 * height
            y1[0, :] = ys[0, :] + 0.5 * height
        else:
            y0[0, :] = 0.0
            y1[0, :] = float(height)
    else:
        mid_y = 0.5 * (ys[:-1, :] + ys[1:, :])
        y0[1:, :] = mid_y
        y1[:-1, :] = mid_y
        if repeat_y:
            seam_t = 0.5 * ((ys[-1, :] - height) + ys[0, :])
            y0[0, :] = seam_t
            y1[-1, :] = seam_t + height
        else:
            y0[0, :] = 0.0
            y1[-1, :] = float(height)

    return x0, y0, x1, y1


def _periodic_delta(delta: np.ndarray, period: float, repeat: bool) -> np.ndarray:
    """Wrap displacement to shortest signed distance in [-period/2, period/2)."""
    if not repeat:
        return delta
    return (delta + 0.5 * period) % period - 0.5 * period


def relax_sampling_grid(
    info_map: np.ndarray,
    out_width: int,
    out_height: int,
    *,
    max_iters: int = 40,
    strength: float = 0.35,
    smoothness: float = 0.0,
    exaggeration: float = 1.0,
    repeat_x: bool = False,
    repeat_y: bool = False,
    tol: float = 0.05,
    show_progress: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place initial grid and iteratively move points via information repulsion.

    Low-information points exert stronger repulsion on their neighbors so that
    low-information cells expand and high-information cells contract until the
    surrounding information per sampling point equalizes.

    Supports planar, cylindrical (repeat_x or repeat_y), and toroidal
    (repeat_x and repeat_y) surface topologies.

    Returns:
        xs: (out_height, out_width) float64 x-coordinates
        ys: (out_height, out_width) float64 y-coordinates
        cell_info: (out_height, out_width) float64 final cell information sums
    """
    H_in, W_in = info_map.shape
    sat = build_integral_image(info_map)

    # Initial uniform grid (supports both square and rectangular output pixels)
    step_x = W_in / out_width
    step_y = H_in / out_height
    init_x = (np.arange(out_width, dtype=np.float64) + 0.5) * step_x
    init_y = (np.arange(out_height, dtype=np.float64) + 0.5) * step_y
    xs, ys = np.meshgrid(init_x, init_y)

    if exaggeration <= 0.0:
        x0, y0, x1, y1 = compute_dual_bounds(
            xs, ys, W_in, H_in, repeat_x=repeat_x, repeat_y=repeat_y
        )
        cell_info = query_box_sums(
            sat, x0, y0, x1, y1, repeat_x=repeat_x, repeat_y=repeat_y
        )
        return xs, ys, cell_info

    # Minimum spacing to strictly prevent grid folding / inversion
    if exaggeration > 1.0:
        gap_ratio = max(0.08, 0.25 / (exaggeration**0.5))
        eff_strength = strength * (exaggeration**0.5)
        max_step_ratio = min(0.6, 0.25 * (exaggeration**0.5))
        long_range_weight = min(1.5, 0.45 * (exaggeration - 1.0))
        strides = (1, 2, 4, 8)
    else:
        gap_ratio = 0.25
        eff_strength = strength * exaggeration
        max_step_ratio = 0.25
        long_range_weight = 0.0
        strides = (1,)

    min_gap_x = max(0.5, step_x * gap_ratio)
    min_gap_y = max(0.5, step_y * gap_ratio)

    cell_info = np.ones((out_height, out_width), dtype=np.float64)
    pbar = tqdm(
        range(max_iters),
        desc="Relaxing sampling grid",
        disable=not show_progress,
        leave=False,
    )

    for it in pbar:
        x0, y0, x1, y1 = compute_dual_bounds(
            xs, ys, W_in, H_in, repeat_x=repeat_x, repeat_y=repeat_y
        )
        cell_info = query_box_sums(
            sat, x0, y0, x1, y1, repeat_x=repeat_x, repeat_y=repeat_y
        )

        # Smooth bounded repulsion pressure in [-1, 1]:
        # smaller surrounding info -> higher pressure -> stronger repulsion
        mean_info = float(np.mean(cell_info)) + 1e-8
        pressure = (mean_info - cell_info) / (mean_info + cell_info + 1e-8)

        fx = np.zeros_like(xs)
        fy = np.zeros_like(ys)

        for stride in strides:
            w_s = 1.0 if stride == 1 else long_range_weight / float(stride**0.5)

            # Horizontal neighbor repulsion at this stride
            if repeat_x:
                if out_width > 2 * stride:
                    dx = _periodic_delta(
                        np.roll(xs, -stride, axis=1) - xs, float(W_in), True
                    )
                    dy = _periodic_delta(
                        np.roll(ys, -stride, axis=1) - ys, float(H_in), repeat_y
                    )
                    dist = np.hypot(dx, dy) + 1e-8
                    ux = dx / dist
                    uy = dy / dist
                    dp = w_s * (pressure - np.roll(pressure, -stride, axis=1))
                    # Apply pair force to both j and (j + stride) % W_out
                    fx += dp * ux
                    fy += dp * uy
                    fx += np.roll(dp * ux, stride, axis=1)
                    fy += np.roll(dp * uy, stride, axis=1)
            elif out_width > stride:
                dx = xs[:, stride:] - xs[:, :-stride]
                dy = _periodic_delta(
                    ys[:, stride:] - ys[:, :-stride], float(H_in), repeat_y
                )
                dist = np.hypot(dx, dy) + 1e-8
                ux = dx / dist
                uy = dy / dist
                dp = w_s * (pressure[:, :-stride] - pressure[:, stride:])
                fx[:, stride:] += dp * ux
                fy[:, stride:] += dp * uy
                fx[:, :-stride] += dp * ux
                fy[:, :-stride] += dp * uy

            # Vertical neighbor repulsion at this stride
            if repeat_y:
                if out_height > 2 * stride:
                    dx = _periodic_delta(
                        np.roll(xs, -stride, axis=0) - xs, float(W_in), repeat_x
                    )
                    dy = _periodic_delta(
                        np.roll(ys, -stride, axis=0) - ys, float(H_in), True
                    )
                    dist = np.hypot(dx, dy) + 1e-8
                    ux = dx / dist
                    uy = dy / dist
                    dp = w_s * (pressure - np.roll(pressure, -stride, axis=0))
                    fx += dp * ux
                    fy += dp * uy
                    fx += np.roll(dp * ux, stride, axis=0)
                    fy += np.roll(dp * uy, stride, axis=0)
            elif out_height > stride:
                dx = _periodic_delta(
                    xs[stride:, :] - xs[:-stride, :], float(W_in), repeat_x
                )
                dy = ys[stride:, :] - ys[:-stride, :]
                dist = np.hypot(dx, dy) + 1e-8
                ux = dx / dist
                uy = dy / dist
                dp = w_s * (pressure[:-stride, :] - pressure[stride:, :])
                fx[stride:, :] += dp * ux
                fy[stride:, :] += dp * uy
                fx[:-stride, :] += dp * ux
                fy[:-stride, :] += dp * uy

        # Gentle Laplacian regularization (periodic-aware)
        if smoothness > 0.0:
            sum_dx = np.zeros_like(xs)
            sum_dy = np.zeros_like(ys)
            cnt = np.zeros_like(xs)

            if out_width > 1:
                if repeat_x:
                    sum_dx += _periodic_delta(np.roll(xs, 1, axis=1) - xs, float(W_in), True)
                    sum_dy += _periodic_delta(np.roll(ys, 1, axis=1) - ys, float(H_in), repeat_y)
                    sum_dx += _periodic_delta(np.roll(xs, -1, axis=1) - xs, float(W_in), True)
                    sum_dy += _periodic_delta(np.roll(ys, -1, axis=1) - ys, float(H_in), repeat_y)
                    cnt += 2.0
                else:
                    sum_dx[:, 1:] += xs[:, :-1] - xs[:, 1:]
                    sum_dy[:, 1:] += _periodic_delta(ys[:, :-1] - ys[:, 1:], float(H_in), repeat_y)
                    cnt[:, 1:] += 1.0
                    sum_dx[:, :-1] += xs[:, 1:] - xs[:, :-1]
                    sum_dy[:, :-1] += _periodic_delta(ys[:, 1:] - ys[:, :-1], float(H_in), repeat_y)
                    cnt[:, :-1] += 1.0

            if out_height > 1:
                if repeat_y:
                    sum_dx += _periodic_delta(np.roll(xs, 1, axis=0) - xs, float(W_in), repeat_x)
                    sum_dy += _periodic_delta(np.roll(ys, 1, axis=0) - ys, float(H_in), True)
                    sum_dx += _periodic_delta(np.roll(xs, -1, axis=0) - xs, float(W_in), repeat_x)
                    sum_dy += _periodic_delta(np.roll(ys, -1, axis=0) - ys, float(H_in), True)
                    cnt += 2.0
                else:
                    sum_dx[1:, :] += _periodic_delta(xs[:-1, :] - xs[1:, :], float(W_in), repeat_x)
                    sum_dy[1:, :] += ys[:-1, :] - ys[1:, :]
                    cnt[1:, :] += 1.0
                    sum_dx[:-1, :] += _periodic_delta(xs[1:, :] - xs[:-1, :], float(W_in), repeat_x)
                    sum_dy[:-1, :] += ys[1:, :] - ys[:-1, :]
                    cnt[:-1, :] += 1.0

            valid = cnt > 0
            lap_x = np.zeros_like(xs)
            lap_y = np.zeros_like(ys)
            lap_x[valid] = sum_dx[valid] / cnt[valid]
            lap_y[valid] = sum_dy[valid] / cnt[valid]
        else:
            lap_x = 0.0
            lap_y = 0.0

        # Damped step size so grid settles smoothly without bouncing
        decay = 0.96**it
        move_x = decay * (eff_strength * 0.3 * step_x * fx + smoothness * lap_x)
        move_y = decay * (eff_strength * 0.3 * step_y * fy + smoothness * lap_y)

        # Clamp per-step displacement to avoid overshooting neighbors
        max_dx = max_step_ratio * step_x
        max_dy = max_step_ratio * step_y
        move_x = np.clip(move_x, -max_dx, max_dx)
        move_y = np.clip(move_y, -max_dy, max_dy)

        new_xs = xs + move_x if repeat_x else np.clip(xs + move_x, 0.5, W_in - 0.5)
        new_ys = ys + move_y if repeat_y else np.clip(ys + move_y, 0.5, H_in - 0.5)

        # Enforce strict monotonicity along rows (x) and columns (y) to prevent folding
        if out_width > 1:
            for j in range(1, out_width):
                new_xs[:, j] = np.maximum(new_xs[:, j], new_xs[:, j - 1] + min_gap_x)
            if repeat_x:
                new_xs[:, -1] = np.minimum(
                    new_xs[:, -1], new_xs[:, 0] + W_in - min_gap_x
                )
            else:
                new_xs[:, -1] = np.minimum(new_xs[:, -1], W_in - 0.5)
            for j in range(out_width - 2, -1, -1):
                new_xs[:, j] = np.minimum(new_xs[:, j], new_xs[:, j + 1] - min_gap_x)

        if out_height > 1:
            for i in range(1, out_height):
                new_ys[i, :] = np.maximum(new_ys[i, :], new_ys[i - 1, :] + min_gap_y)
            if repeat_y:
                new_ys[-1, :] = np.minimum(
                    new_ys[-1, :], new_ys[0, :] + H_in - min_gap_y
                )
            else:
                new_ys[-1, :] = np.minimum(new_ys[-1, :], H_in - 0.5)
            for i in range(out_height - 2, -1, -1):
                new_ys[i, :] = np.minimum(new_ys[i, :], new_ys[i + 1, :] - min_gap_y)

        max_shift = float(
            max(
                np.max(np.abs(new_xs - xs)),
                np.max(np.abs(new_ys - ys)),
            )
        )
        xs = new_xs
        ys = new_ys

        pbar.set_postfix(shift=f"{max_shift:.3f}px")
        if max_shift < tol:
            break

    # Final cell info after convergence
    x0, y0, x1, y1 = compute_dual_bounds(
        xs, ys, W_in, H_in, repeat_x=repeat_x, repeat_y=repeat_y
    )
    cell_info = query_box_sums(
        sat, x0, y0, x1, y1, repeat_x=repeat_x, repeat_y=repeat_y
    )
    return xs, ys, cell_info
