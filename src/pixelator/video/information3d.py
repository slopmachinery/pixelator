"""3D spatiotemporal information density map in OKLab space."""

from __future__ import annotations

import numpy as np


def _box_blur_1d(
    arr: np.ndarray,
    radius: int,
    axis: int,
    *,
    repeat: bool = False,
) -> np.ndarray:
    """Fast 1D box blur along `axis` using prefix sums."""
    if radius <= 0 or arr.shape[axis] <= 1:
        return arr

    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (radius, radius)
    padded = np.pad(
        arr.astype(np.float64, copy=False),
        pad_width,
        mode="wrap" if repeat else "edge",
    )

    cs_shape = list(padded.shape)
    cs_shape[axis] += 1
    cs = np.zeros(cs_shape, dtype=np.float64)

    dst = [slice(None)] * arr.ndim
    dst[axis] = slice(1, None)
    cs[tuple(dst)] = np.cumsum(padded, axis=axis)

    n = arr.shape[axis]
    k = 2 * radius + 1
    hi = [slice(None)] * arr.ndim
    lo = [slice(None)] * arr.ndim
    hi[axis] = slice(k, k + n)
    lo[axis] = slice(0, n)

    return ((cs[tuple(hi)] - cs[tuple(lo)]) / float(k)).astype(np.float32)


def _box_blur_3d(
    arr: np.ndarray,
    r_t: int,
    r_y: int,
    r_x: int,
    *,
    repeat_t: bool = False,
    repeat_y: bool = False,
    repeat_x: bool = False,
) -> np.ndarray:
    """Separable 3D box blur along axes (T, Y, X)."""
    out = arr
    if r_t > 0:
        out = _box_blur_1d(out, r_t, axis=0, repeat=repeat_t)
    if r_y > 0:
        out = _box_blur_1d(out, r_y, axis=1, repeat=repeat_y)
    if r_x > 0:
        out = _box_blur_1d(out, r_x, axis=2, repeat=repeat_x)
    return out


def _multiscale_laplacian_3d(
    oklab: np.ndarray,
    weights: np.ndarray,
    *,
    temporal: bool = False,
    repeat_t: bool = False,
    repeat_y: bool = False,
    repeat_x: bool = False,
) -> np.ndarray:
    """Multi-scale DoG/Laplacian response |p - local_mean(p)| in OKLab."""
    scales = ((0, 1), (1, 2), (2, 4)) if temporal else ((0, 1), (0, 2), (0, 4))
    acc = np.zeros(oklab.shape[:3], dtype=np.float32)
    for r_t, r_s in scales:
        blurred = _box_blur_3d(
            oklab,
            r_t,
            r_s,
            r_s,
            repeat_t=repeat_t,
            repeat_y=repeat_y,
            repeat_x=repeat_x,
        )
        diff = oklab - blurred
        mag = np.sqrt(np.sum((diff * diff) * weights, axis=-1))
        acc += mag / float(len(scales))
    return acc


def compute_information_map_3d(
    oklab: np.ndarray,
    *,
    mode: str = "laplacian",
    denoise_radius: int = 0,
    variance_radius: int = 2,
    variance_t: int = 1,
    temporal: bool = False,
    base_floor: float = 0.08,
    exaggeration: float = 1.0,
    repeat_x: bool = False,
    repeat_y: bool = False,
    repeat_t: bool = False,
) -> np.ndarray:
    """Estimate per-voxel information density in OKLab (T, H, W, 3).

    When `temporal=False` (default), each frame's information map is computed
    purely spatially (treating frames as discrete snapshots without motion
    trails). Set `temporal=True` to include temporal neighbors along T.

    Returns a float32 array of shape (T, H, W) normalized so its mean is 1.0.
    """
    if mode not in ("laplacian", "edge", "hybrid"):
        raise ValueError(f"Unknown info mode: {mode!r}")

    r_denoise_t = min(1, denoise_radius) if temporal else 0
    r_var_t = variance_t if temporal else 0

    smooth = (
        _box_blur_3d(
            oklab,
            r_denoise_t,
            denoise_radius,
            denoise_radius,
            repeat_t=repeat_t,
            repeat_y=repeat_y,
            repeat_x=repeat_x,
        )
        if denoise_radius > 0
        else oklab
    )

    weights = np.array([1.0, 1.5, 1.5], dtype=np.float32)

    # Local OKLab color variance (entropy proxy)
    mean_local = _box_blur_3d(
        smooth,
        r_var_t,
        variance_radius,
        variance_radius,
        repeat_t=repeat_t,
        repeat_y=repeat_y,
        repeat_x=repeat_x,
    )
    mean_sq = _box_blur_3d(
        smooth * smooth,
        r_var_t,
        variance_radius,
        variance_radius,
        repeat_t=repeat_t,
        repeat_y=repeat_y,
        repeat_x=repeat_x,
    )
    var_local = np.maximum(mean_sq - mean_local * mean_local, 0.0)
    var_scalar = np.sum(var_local * weights, axis=-1)
    entropy_proxy = np.log1p(var_scalar * 80.0)
    e_norm = entropy_proxy / (float(np.mean(entropy_proxy)) + 1e-6)

    floor = base_floor if exaggeration == 1.0 else base_floor / max(exaggeration, 0.25)

    if mode == "laplacian":
        lap = _multiscale_laplacian_3d(
            smooth,
            weights,
            temporal=temporal,
            repeat_t=repeat_t,
            repeat_y=repeat_y,
            repeat_x=repeat_x,
        )
        l_norm = lap / (float(np.mean(lap)) + 1e-6)
        info = 0.75 * l_norm + 0.25 * e_norm + floor
    else:
        pad_y = np.pad(
            smooth,
            ((0, 0), (1, 1), (0, 0), (0, 0)),
            mode="wrap" if repeat_y else "edge",
        )
        pad_x = np.pad(
            smooth,
            ((0, 0), (0, 0), (1, 1), (0, 0)),
            mode="wrap" if repeat_x else "edge",
        )
        gy = 0.5 * (pad_y[:, 2:] - pad_y[:, :-2])
        gx = 0.5 * (pad_x[:, :, 2:] - pad_x[:, :, :-2])
        grad_sq = gy * gy + gx * gx
        if temporal:
            pad_t = np.pad(
                smooth,
                ((1, 1), (0, 0), (0, 0), (0, 0)),
                mode="wrap" if repeat_t else "edge",
            )
            gt = 0.5 * (pad_t[2:] - pad_t[:-2])
            grad_sq = grad_sq + gt * gt
        grad_mag = np.sqrt(np.sum(grad_sq * weights, axis=-1))
        g_norm = grad_mag / (float(np.mean(grad_mag)) + 1e-6)

        if mode == "edge":
            info = 0.6 * g_norm + 0.4 * e_norm + floor
        else:
            lap = _multiscale_laplacian_3d(
                smooth,
                weights,
                temporal=temporal,
                repeat_t=repeat_t,
                repeat_y=repeat_y,
                repeat_x=repeat_x,
            )
            l_norm = lap / (float(np.mean(lap)) + 1e-6)
            info = 0.45 * l_norm + 0.3 * g_norm + 0.25 * e_norm + floor

    if exaggeration != 1.0:
        info = np.power(np.maximum(info, 1e-6), exaggeration)

    info = info / (float(np.mean(info)) + 1e-8)
    return info.astype(np.float32)
