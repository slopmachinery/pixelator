"""Per-pixel information density map estimation in OKLab space."""

from __future__ import annotations

import numpy as np


def _pad_spatial(
    arr: np.ndarray,
    pad_y: int,
    pad_x: int,
    *,
    repeat_x: bool = False,
    repeat_y: bool = False,
) -> np.ndarray:
    """Pad spatial axes (0=Y, 1=X) with wrap (periodic) or edge mode."""
    extra = [(0, 0)] * (arr.ndim - 2)
    out = arr
    if pad_y > 0:
        out = np.pad(
            out,
            [(pad_y, pad_y), (0, 0), *extra],
            mode="wrap" if repeat_y else "edge",
        )
    if pad_x > 0:
        out = np.pad(
            out,
            [(0, 0), (pad_x, pad_x), *extra],
            mode="wrap" if repeat_x else "edge",
        )
    return out


def _box_blur_2d(
    arr: np.ndarray,
    radius: int,
    *,
    repeat_x: bool = False,
    repeat_y: bool = False,
) -> np.ndarray:
    """Fast box blur along spatial axes (H, W, ...) using integral images."""
    if radius <= 0:
        return arr

    padded = _pad_spatial(
        arr.astype(np.float64, copy=False),
        radius,
        radius,
        repeat_x=repeat_x,
        repeat_y=repeat_y,
    )

    # 2D prefix sum with leading zero row & column
    H_p, W_p = padded.shape[:2]
    rest = padded.shape[2:]
    cs = np.zeros((H_p + 1, W_p + 1, *rest), dtype=np.float64)
    cs[1:, 1:] = padded.cumsum(axis=0).cumsum(axis=1)

    H, W = arr.shape[:2]
    k = 2 * radius + 1
    total = (
        cs[k : k + H, k : k + W]
        - cs[0:H, k : k + W]
        - cs[k : k + H, 0:W]
        + cs[0:H, 0:W]
    )
    return (total / (k * k)).astype(np.float32)


def _multiscale_laplacian(
    oklab: np.ndarray,
    weights: np.ndarray,
    radii: tuple[int, ...] = (1, 2, 4),
    *,
    repeat_x: bool = False,
    repeat_y: bool = False,
) -> np.ndarray:
    """Multi-scale DoG/Laplacian response |p - local_mean(p)| in OKLab.

    Unlike 1st-order gradients (which dip to 0 at the center of an outline and
    produce double ridges on both sides), multi-scale |p - blur(p)| peaks
    directly on the center of thin and medium outlines.
    """
    acc = np.zeros(oklab.shape[:2], dtype=np.float32)
    for r in radii:
        blurred = _box_blur_2d(oklab, r, repeat_x=repeat_x, repeat_y=repeat_y)
        diff = oklab - blurred
        mag = np.sqrt(np.sum((diff * diff) * weights, axis=-1))
        acc += mag / float(len(radii))
    return acc


def compute_information_map(
    oklab: np.ndarray,
    *,
    alpha: np.ndarray | None = None,
    mode: str = "laplacian",
    denoise_radius: int = 0,
    variance_radius: int = 2,
    base_floor: float = 0.08,
    exaggeration: float = 1.0,
    repeat_x: bool = False,
    repeat_y: bool = False,
) -> np.ndarray:
    """Estimate per-pixel information density (bits/complexity proxy) in OKLab.

    When `alpha` (H, W) in [0, 1] is provided, RGB is weighted by alpha so
    hidden garbage colors in transparent regions produce zero information,
    while silhouette alpha transitions contribute strongly to the info map.

    Modes:
        - "laplacian": multi-scale Laplacian/DoG |p - local_mean| + local variance
          (peaks directly on outlines/ridges rather than splitting to both sides).
        - "edge": 1st-order central-difference gradient + local variance.
        - "hybrid": combination of laplacian, edge, and local variance.

    exaggeration:
        1.0 keeps default contrast; > 1.0 steepens high-vs-low info contrast
        so low-info backgrounds shrink more strongly; < 1.0 softens it.

    Returns a float32 array of shape (H, W) normalized so its mean is 1.0.
    """
    if mode not in ("laplacian", "edge", "hybrid"):
        raise ValueError(f"Unknown info mode: {mode!r}")

    if alpha is not None:
        a = alpha.astype(np.float32, copy=False)[..., None]
        feat = np.concatenate([oklab * a, a], axis=-1)
        weights = np.array([1.0, 1.5, 1.5, 1.25], dtype=np.float32)
    else:
        feat = oklab
        weights = np.array([1.0, 1.5, 1.5], dtype=np.float32)

    # Optional smoothing only for information estimation to suppress noise
    smooth = (
        _box_blur_2d(feat, denoise_radius, repeat_x=repeat_x, repeat_y=repeat_y)
        if denoise_radius > 0
        else feat
    )

    # Local OKLab (+ alpha) variance (entropy proxy: log(1 + scale * var))
    mean_local = _box_blur_2d(
        smooth, variance_radius, repeat_x=repeat_x, repeat_y=repeat_y
    )
    mean_sq = _box_blur_2d(
        smooth * smooth, variance_radius, repeat_x=repeat_x, repeat_y=repeat_y
    )
    var_local = np.maximum(mean_sq - mean_local * mean_local, 0.0)
    var_scalar = np.sum(var_local * weights, axis=-1)
    entropy_proxy = np.log1p(var_scalar * 80.0)
    e_norm = entropy_proxy / (float(np.mean(entropy_proxy)) + 1e-6)

    floor = base_floor if exaggeration == 1.0 else base_floor / max(exaggeration, 0.25)

    if mode == "laplacian":
        lap = _multiscale_laplacian(
            smooth, weights, repeat_x=repeat_x, repeat_y=repeat_y
        )
        l_norm = lap / (float(np.mean(lap)) + 1e-6)
        info = 0.75 * l_norm + 0.25 * e_norm + floor
    else:
        padded = _pad_spatial(smooth, 1, 1, repeat_x=repeat_x, repeat_y=repeat_y)
        gx = 0.5 * (padded[1:-1, 2:, :] - padded[1:-1, :-2, :])
        gy = 0.5 * (padded[2:, 1:-1, :] - padded[:-2, 1:-1, :])
        grad_mag = np.sqrt(np.sum((gx * gx + gy * gy) * weights, axis=-1))
        g_norm = grad_mag / (float(np.mean(grad_mag)) + 1e-6)

        if mode == "edge":
            info = 0.6 * g_norm + 0.4 * e_norm + floor
        else:  # hybrid
            lap = _multiscale_laplacian(
                smooth, weights, repeat_x=repeat_x, repeat_y=repeat_y
            )
            l_norm = lap / (float(np.mean(lap)) + 1e-6)
            info = 0.45 * l_norm + 0.3 * g_norm + 0.25 * e_norm + floor

    if exaggeration != 1.0:
        info = np.power(np.maximum(info, 1e-6), exaggeration)

    info = info / (float(np.mean(info)) + 1e-8)
    return info.astype(np.float32)
