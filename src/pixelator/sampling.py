"""Color sampling (nearest or info-adaptive weighted k-means++) and palette quantization."""

from __future__ import annotations

import math

import numpy as np
from tqdm import tqdm

from pixelator.color import oklab_to_oklch, oklab_to_srgb, oklch_to_oklab
from pixelator.grid import compute_dual_bounds


def weighted_kmeans_pp(
    points: np.ndarray,
    weights: np.ndarray,
    k: int,
    rng: np.random.Generator,
    max_iters: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Run weighted k-means++ on (N, D) points in OKLab space.

    Returns:
        centers: (k, D) float32 cluster centroids
        labels: (N,) int64 cluster assignments
    """
    n, d = points.shape
    if k <= 1 or n <= 1:
        w_sum = float(np.sum(weights))
        if w_sum <= 0.0:
            center = np.mean(points, axis=0, keepdims=True)
        else:
            center = (weights[:, None] * points).sum(axis=0, keepdims=True) / w_sum
        return center.astype(np.float32), np.zeros(n, dtype=np.int64)

    k = min(k, n)
    centers = np.empty((k, d), dtype=np.float32)

    # k-means++ initialization (weighted)
    w_probs = weights / (float(np.sum(weights)) + 1e-12)
    first_idx = int(rng.choice(n, p=w_probs))
    centers[0] = points[first_idx]

    diff = points - centers[0]
    min_dist_sq = np.sum(diff * diff, axis=1)

    for c in range(1, k):
        probs = weights * min_dist_sq
        total = float(np.sum(probs))
        if total <= 1e-12:
            idx = int(rng.integers(0, n))
        else:
            probs = probs / total
            idx = int(rng.choice(n, p=probs))
        centers[c] = points[idx]
        diff = points - centers[c]
        dist_sq = np.sum(diff * diff, axis=1)
        min_dist_sq = np.minimum(min_dist_sq, dist_sq)

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(max_iters):
        # Assign each point to nearest center
        dists = np.sum(
            (points[:, None, :] - centers[None, :, :]) ** 2,
            axis=2,
        )
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels

        # Update centroids using weighted mean
        for c in range(k):
            mask = labels == c
            if not np.any(mask):
                continue
            w_c = weights[mask]
            w_sum = float(np.sum(w_c))
            if w_sum > 1e-12:
                centers[c] = (w_c[:, None] * points[mask]).sum(axis=0) / w_sum

    return centers, labels


def sample_colors(
    oklab: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    cell_info: np.ndarray,
    *,
    alpha: np.ndarray | None = None,
    alpha_threshold: float = 0.5,
    mode: str = "kmeans",
    max_k: int = 6,
    var_threshold: float = 0.0004,
    repeat_x: bool = False,
    repeat_y: bool = False,
    seed: int = 42,
    show_progress: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Sample one OKLab color per sampling point (and optional transparent mask).

    Modes:
        - "nearest": directly sample the nearest source pixel.
        - "kmeans": info-adaptive distance-weighted k-means++ within each cell,
          selecting the cluster with maximum distance-weighted support.

    Returns:
        sampled: (H_out, W_out, 3) float32 OKLab colors
        transparent_mask: (H_out, W_out) bool mask (True = transparent) if `alpha`
            is provided, else None.
    """
    H_in, W_in, _ = oklab.shape
    H_out, W_out = xs.shape

    if mode == "nearest":
        if repeat_x:
            ix = np.round(xs).astype(np.int64) % W_in
        else:
            ix = np.clip(np.round(xs).astype(np.int64), 0, W_in - 1)
        if repeat_y:
            iy = np.round(ys).astype(np.int64) % H_in
        else:
            iy = np.clip(np.round(ys).astype(np.int64), 0, H_in - 1)
        t_mask = (alpha[iy, ix] < alpha_threshold) if alpha is not None else None
        return oklab[iy, ix].astype(np.float32), t_mask

    if mode != "kmeans":
        raise ValueError(f"Unknown sample mode: {mode!r}")

    x0, y0, x1, y1 = compute_dual_bounds(
        xs, ys, W_in, H_in, repeat_x=repeat_x, repeat_y=repeat_y
    )
    sampled = np.zeros((H_out, W_out, 3), dtype=np.float32)
    t_mask = np.zeros((H_out, W_out), dtype=bool) if alpha is not None else None
    rng = np.random.default_rng(seed)

    # Normalize cell info for adaptive cluster count scaling
    mean_info = float(np.mean(cell_info)) + 1e-8

    pbar = tqdm(
        range(H_out),
        desc="Sampling colors",
        disable=not show_progress,
        leave=False,
    )

    for i in pbar:
        for j in range(W_out):
            if repeat_x:
                ix0 = int(math.floor(x0[i, j]))
                ix1 = max(ix0 + 1, min(ix0 + W_in, int(math.ceil(x1[i, j]))))
                xs_raw = np.arange(ix0, ix1, dtype=np.int64)
                xs_idx = xs_raw % W_in
            else:
                ix0 = max(0, min(W_in - 1, int(math.floor(x0[i, j]))))
                ix1 = max(ix0 + 1, min(W_in, int(math.ceil(x1[i, j]))))
                xs_raw = np.arange(ix0, ix1, dtype=np.int64)
                xs_idx = xs_raw

            if repeat_y:
                iy0 = int(math.floor(y0[i, j]))
                iy1 = max(iy0 + 1, min(iy0 + H_in, int(math.ceil(y1[i, j]))))
                ys_raw = np.arange(iy0, iy1, dtype=np.int64)
                ys_idx = ys_raw % H_in
            else:
                iy0 = max(0, min(H_in - 1, int(math.floor(y0[i, j]))))
                iy1 = max(iy0 + 1, min(H_in, int(math.ceil(y1[i, j]))))
                ys_raw = np.arange(iy0, iy1, dtype=np.int64)
                ys_idx = ys_raw

            if repeat_x or repeat_y:
                patch = oklab[np.ix_(ys_idx, xs_idx)]
                a_patch = alpha[np.ix_(ys_idx, xs_idx)] if alpha is not None else None
            else:
                patch = oklab[iy0:iy1, ix0:ix1]  # (ph, pw, 3)
                a_patch = alpha[iy0:iy1, ix0:ix1] if alpha is not None else None

            ph, pw, _ = patch.shape
            n_px = ph * pw

            if n_px == 1:
                if a_patch is not None and float(a_patch[0, 0]) < alpha_threshold:
                    assert t_mask is not None
                    t_mask[i, j] = True
                else:
                    sampled[i, j] = patch[0, 0]
                continue

            cx = xs[i, j]
            cy = ys[i, j]

            # Distance-decayed Gaussian weights centered at the sampling point
            px = xs_raw.astype(np.float32) + 0.5
            py = ys_raw.astype(np.float32) + 0.5
            dx = px[None, :] - cx
            dy = py[:, None] - cy

            sigma_x = max(0.75, 0.35 * pw)
            sigma_y = max(0.75, 0.35 * ph)
            w = np.exp(-0.5 * ((dx / sigma_x) ** 2 + (dy / sigma_y) ** 2))
            w_flat = w.reshape(-1).astype(np.float32)
            pts = patch.reshape(-1, 3)

            if a_patch is not None:
                a_flat = a_patch.reshape(-1).astype(np.float32)
                cell_alpha = float(np.sum(w_flat * a_flat) / (float(np.sum(w_flat)) + 1e-12))
                if cell_alpha < alpha_threshold:
                    assert t_mask is not None
                    t_mask[i, j] = True
                    continue
                # Weight colors by alpha so transparent pixels never bleed into edges
                w_flat = w_flat * a_flat
                valid = w_flat > 1e-6
                if not np.any(valid):
                    assert t_mask is not None
                    t_mask[i, j] = True
                    continue
                pts = pts[valid]
                w_flat = w_flat[valid]

            # Weighted mean & color variance in OKLab
            w_sum = float(np.sum(w_flat)) + 1e-12
            mean_col = (w_flat[:, None] * pts).sum(axis=0) / w_sum
            diff = pts - mean_col
            color_var = float(np.sum(w_flat * np.sum(diff * diff, axis=1)) / w_sum)

            # Flat / low-information cell -> k=1 (clean weighted mean, no over-splitting)
            if color_var < var_threshold or len(pts) <= 1:
                sampled[i, j] = mean_col
                continue

            # Determine cluster count from cell information & color spread, capped at sqrt(N) & max_k
            info_ratio = float(cell_info[i, j]) / mean_info
            spread_factor = math.sqrt(color_var / var_threshold)
            k_est = int(round(1.0 + 0.8 * math.log1p(spread_factor * info_ratio)))
            k_cap = min(max_k, max(2, int(math.sqrt(len(pts)))))
            k = max(2, min(k_est, k_cap))

            centers, labels = weighted_kmeans_pp(pts, w_flat, k, rng, max_iters=10)

            # Pick the cluster with the largest distance-weighted support
            cluster_weights = np.bincount(labels, weights=w_flat, minlength=len(centers))
            best_c = int(np.argmax(cluster_weights))
            sampled[i, j] = centers[best_c]

    return sampled, t_mask


def _oklab_in_srgb_gamut(oklab: np.ndarray) -> np.ndarray:
    """Return boolean mask of OKLab colors (..., 3) that lie within linear sRGB [0, 1]."""
    L = oklab[..., 0]
    a = oklab[..., 1]
    b = oklab[..., 2]

    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b

    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_

    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_ = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s

    eps = 1e-4
    return (
        (r >= -eps) & (r <= 1.0 + eps)
        & (g >= -eps) & (g <= 1.0 + eps)
        & (b_ >= -eps) & (b_ <= 1.0 + eps)
    )


def restore_palette_chroma(
    centers: np.ndarray,
    pts: np.ndarray,
    labels: np.ndarray,
    *,
    strength: float = 1.0,
    percentile: float = 75.0,
) -> np.ndarray:
    """Restore OKLch chroma lost during k-means averaging by referencing source pixels.

    For each palette color c, computes the `percentile`-th chroma of the source
    pixels assigned to cluster c, moves the centroid's chroma toward that
    reference proportionally to `strength`, and clamps along the constant-(L, h)
    ray to stay strictly inside the sRGB gamut (no hue shift).
    """
    if strength <= 0.0 or len(centers) == 0:
        return centers

    lch = oklab_to_oklch(centers).astype(np.float64)
    pts_c = np.hypot(pts[:, 1], pts[:, 2])

    lo_c = lch[:, 1].copy()
    target_c = lo_c.copy()

    for c in range(len(centers)):
        # Skip near-achromatic centroids where hue is unstable
        if lo_c[c] < 1e-3:
            continue
        mask = labels == c
        if not np.any(mask):
            continue
        ref_c = float(np.percentile(pts_c[mask], percentile))
        if ref_c > lo_c[c]:
            target_c[c] = lo_c[c] + strength * (ref_c - lo_c[c])

    # Gamut-safe binary search along constant (L, h) ray
    hi_c = target_c.copy()
    cand_lch = lch.copy()
    cand_lch[:, 1] = hi_c
    in_gamut = _oklab_in_srgb_gamut(oklch_to_oklab(cand_lch))

    # Only binary-search entries that exceed the sRGB gamut
    need_clamp = (~in_gamut) & (hi_c > lo_c)
    if np.any(need_clamp):
        low = lo_c[need_clamp]
        high = hi_c[need_clamp]
        sub_lch = lch[need_clamp].copy()
        for _ in range(10):
            mid = 0.5 * (low + high)
            sub_lch[:, 1] = mid
            ok = _oklab_in_srgb_gamut(oklch_to_oklab(sub_lch))
            low = np.where(ok, mid, low)
            high = np.where(ok, high, mid)
        hi_c[need_clamp] = low

    lch[:, 1] = hi_c
    return oklch_to_oklab(lch).astype(np.float32)


def quantize_palette(
    oklab_img: np.ndarray,
    palette_size: int,
    *,
    transparent_mask: np.ndarray | None = None,
    chroma_restore: float = 1.0,
    chroma_percentile: float = 75.0,
    seed: int = 42,
    max_iters: int = 30,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Quantize an OKLab image (H, W, 3) to `palette_size` colors via k-means++.

    When `transparent_mask` (H, W) is provided:
        - Index 0 is reserved for transparent pixels.
        - Opaque pixels are quantized into `palette_size - 1` colors (indices 1..K-1).

    Returns:
        quantized_oklab: (H, W, 3) float32 OKLab colors
        palette_rgb: (K, 3) uint8 palette (None if palette_size <= 0)
        indices: (H, W) int64 palette indices (None if palette_size <= 0)
    """
    if palette_size <= 0:
        return oklab_img, None, None

    H, W, _ = oklab_img.shape
    rng = np.random.default_rng(seed)

    if transparent_mask is None:
        pts = oklab_img.reshape(-1, 3).astype(np.float32)
        weights = np.ones(pts.shape[0], dtype=np.float32)
        centers, labels = weighted_kmeans_pp(
            pts,
            weights,
            k=palette_size,
            rng=rng,
            max_iters=max_iters,
        )
        if chroma_restore > 0.0:
            centers = restore_palette_chroma(
                centers,
                pts,
                labels,
                strength=chroma_restore,
                percentile=chroma_percentile,
            )
        pal_rgb = np.clip(oklab_to_srgb(centers) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        return centers[labels].reshape(H, W, 3), pal_rgb, labels.reshape(H, W)

    # Alpha-aware quantization: reserve index 0 for transparent pixels
    opaque_mask = ~transparent_mask
    n_opaque = int(np.sum(opaque_mask))
    k_opaque = max(0, palette_size - 1)

    indices = np.zeros((H, W), dtype=np.int64)
    out_oklab = np.zeros((H, W, 3), dtype=np.float32)

    if n_opaque == 0 or k_opaque == 0:
        pal_rgb = np.zeros((max(1, palette_size), 3), dtype=np.uint8)
        return out_oklab, pal_rgb, indices

    opaque_pts = oklab_img[opaque_mask].astype(np.float32)
    weights = np.ones(n_opaque, dtype=np.float32)
    centers, labels = weighted_kmeans_pp(
        opaque_pts,
        weights,
        k=k_opaque,
        rng=rng,
        max_iters=max_iters,
    )
    if chroma_restore > 0.0:
        centers = restore_palette_chroma(
            centers,
            opaque_pts,
            labels,
            strength=chroma_restore,
            percentile=chroma_percentile,
        )

    out_oklab[opaque_mask] = centers[labels]
    indices[opaque_mask] = labels + 1  # Shift opaque indices to 1..k_opaque

    opaque_rgb = np.clip(oklab_to_srgb(centers) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    pal_rgb = np.zeros((len(opaque_rgb) + 1, 3), dtype=np.uint8)
    pal_rgb[1:] = opaque_rgb  # Index 0 is transparent (black placeholder in palette table)
    return out_oklab, pal_rgb, indices
