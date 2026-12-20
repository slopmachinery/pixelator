"""3D spatiotemporal color sampling and shared / per-frame palette quantization."""

from __future__ import annotations

import math

import numpy as np
from tqdm import tqdm

from pixelator.color import oklab_to_srgb
from pixelator.sampling import restore_palette_chroma, weighted_kmeans_pp
from pixelator.video.grid3d import compute_dual_bounds_3d


def sample_colors_3d(
    oklab_vol: np.ndarray,
    ts: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    cell_info: np.ndarray,
    *,
    mode: str = "kmeans",
    max_k: int = 6,
    var_threshold: float = 0.0004,
    temporal: bool = False,
    repeat_t: bool = False,
    repeat_y: bool = False,
    repeat_x: bool = False,
    seed: int = 42,
    show_progress: bool = True,
) -> np.ndarray:
    """Sample one OKLab color per 3D sampling point (T_out, H_out, W_out, 3).

    When `temporal=False` (default), kmeans mode samples only from the nearest
    single frame `round(ts)` (2D spatial cell) to avoid temporal ghosting.
    Set `temporal=True` to pool voxels across the full temporal cell `[t0, t1)`.
    """
    T_in, H_in, W_in, _ = oklab_vol.shape
    T_out, H_out, W_out = ts.shape

    if mode == "nearest":
        it = (
            np.round(ts).astype(np.int64) % T_in
            if repeat_t
            else np.clip(np.round(ts).astype(np.int64), 0, T_in - 1)
        )
        iy = (
            np.round(ys).astype(np.int64) % H_in
            if repeat_y
            else np.clip(np.round(ys).astype(np.int64), 0, H_in - 1)
        )
        ix = (
            np.round(xs).astype(np.int64) % W_in
            if repeat_x
            else np.clip(np.round(xs).astype(np.int64), 0, W_in - 1)
        )
        return oklab_vol[it, iy, ix].astype(np.float32)

    if mode != "kmeans":
        raise ValueError(f"Unknown sample mode: {mode!r}")

    t0, y0, x0, t1, y1, x1 = compute_dual_bounds_3d(
        ts, ys, xs, T_in, H_in, W_in,
        repeat_t=repeat_t, repeat_y=repeat_y, repeat_x=repeat_x,
    )
    sampled = np.empty((T_out, H_out, W_out, 3), dtype=np.float32)
    rng = np.random.default_rng(seed)
    mean_info = float(np.mean(cell_info)) + 1e-8

    pbar = tqdm(
        range(T_out),
        desc="Sampling colors" if not temporal else "Sampling 3D colors",
        disable=not show_progress,
        leave=False,
    )

    for t in pbar:
        for i in range(H_out):
            for j in range(W_out):
                if repeat_y:
                    iy0 = int(math.floor(y0[t, i, j]))
                    iy1 = max(iy0 + 1, min(iy0 + H_in, int(math.ceil(y1[t, i, j]))))
                    ys_raw = np.arange(iy0, iy1, dtype=np.int64)
                    ys_idx = ys_raw % H_in
                else:
                    iy0 = max(0, min(H_in - 1, int(math.floor(y0[t, i, j]))))
                    iy1 = max(iy0 + 1, min(H_in, int(math.ceil(y1[t, i, j]))))
                    ys_raw = np.arange(iy0, iy1, dtype=np.int64)
                    ys_idx = ys_raw

                if repeat_x:
                    ix0 = int(math.floor(x0[t, i, j]))
                    ix1 = max(ix0 + 1, min(ix0 + W_in, int(math.ceil(x1[t, i, j]))))
                    xs_raw = np.arange(ix0, ix1, dtype=np.int64)
                    xs_idx = xs_raw % W_in
                else:
                    ix0 = max(0, min(W_in - 1, int(math.floor(x0[t, i, j]))))
                    ix1 = max(ix0 + 1, min(W_in, int(math.ceil(x1[t, i, j]))))
                    xs_raw = np.arange(ix0, ix1, dtype=np.int64)
                    xs_idx = xs_raw

                ct = ts[t, i, j]
                cy = ys[t, i, j]
                cx = xs[t, i, j]

                dy = (ys_raw.astype(np.float32) + 0.5) - cy
                dx = (xs_raw.astype(np.float32) + 0.5) - cx

                if not temporal:
                    # Single-frame discrete 2D spatial sampling at nearest frame
                    it = (
                        int(round(ct)) % T_in
                        if repeat_t
                        else max(0, min(T_in - 1, int(round(ct))))
                    )
                    if repeat_y or repeat_x:
                        patch = oklab_vol[it][np.ix_(ys_idx, xs_idx)]
                    else:
                        patch = oklab_vol[it, iy0:iy1, ix0:ix1]

                    ph, pw, _ = patch.shape
                    n_vox = ph * pw
                    if n_vox == 1:
                        sampled[t, i, j] = patch[0, 0]
                        continue

                    sigma_y = max(0.75, 0.35 * ph)
                    sigma_x = max(0.75, 0.35 * pw)
                    wy = np.exp(-0.5 * (dy / sigma_y) ** 2)
                    wx = np.exp(-0.5 * (dx / sigma_x) ** 2)
                    w_flat = (wy[:, None] * wx[None, :]).reshape(-1).astype(np.float32)
                    pts = patch.reshape(-1, 3)
                else:
                    if repeat_t:
                        it0 = int(math.floor(t0[t, i, j]))
                        it1 = max(it0 + 1, min(it0 + T_in, int(math.ceil(t1[t, i, j]))))
                        ts_raw = np.arange(it0, it1, dtype=np.int64)
                        ts_idx = ts_raw % T_in
                    else:
                        it0 = max(0, min(T_in - 1, int(math.floor(t0[t, i, j]))))
                        it1 = max(it0 + 1, min(T_in, int(math.ceil(t1[t, i, j]))))
                        ts_raw = np.arange(it0, it1, dtype=np.int64)
                        ts_idx = ts_raw

                    if repeat_t or repeat_y or repeat_x:
                        patch = oklab_vol[np.ix_(ts_idx, ys_idx, xs_idx)]
                    else:
                        patch = oklab_vol[it0:it1, iy0:iy1, ix0:ix1]

                    pt, ph, pw, _ = patch.shape
                    n_vox = pt * ph * pw
                    if n_vox == 1:
                        sampled[t, i, j] = patch[0, 0, 0]
                        continue

                    dt = (ts_raw.astype(np.float32) + 0.5) - ct
                    sigma_t = max(0.75, 0.35 * pt)
                    sigma_y = max(0.75, 0.35 * ph)
                    sigma_x = max(0.75, 0.35 * pw)

                    wt = np.exp(-0.5 * (dt / sigma_t) ** 2)
                    wy = np.exp(-0.5 * (dy / sigma_y) ** 2)
                    wx = np.exp(-0.5 * (dx / sigma_x) ** 2)
                    w_flat = (
                        wt[:, None, None] * wy[None, :, None] * wx[None, None, :]
                    ).reshape(-1).astype(np.float32)
                    pts = patch.reshape(-1, 3)

                # Subsample very large cells for speed while preserving weights
                if n_vox > 256:
                    stride = max(2, n_vox // 256)
                    pts = pts[::stride]
                    w_flat = w_flat[::stride]

                w_sum = float(np.sum(w_flat)) + 1e-12
                mean_col = (w_flat[:, None] * pts).sum(axis=0) / w_sum
                diff = pts - mean_col
                color_var = float(np.sum(w_flat * np.sum(diff * diff, axis=1)) / w_sum)

                if color_var < var_threshold:
                    sampled[t, i, j] = mean_col
                    continue

                info_ratio = float(cell_info[t, i, j]) / mean_info
                spread_factor = math.sqrt(color_var / var_threshold)
                k_est = int(round(1.0 + 0.8 * math.log1p(spread_factor * info_ratio)))
                k_cap = min(max_k, max(2, int(math.sqrt(len(pts)))))
                k = max(2, min(k_est, k_cap))

                centers, labels = weighted_kmeans_pp(pts, w_flat, k, rng, max_iters=8)
                cluster_weights = np.bincount(
                    labels, weights=w_flat, minlength=len(centers)
                )
                sampled[t, i, j] = centers[int(np.argmax(cluster_weights))]

    return sampled


def _oklab_to_uint8(oklab: np.ndarray) -> np.ndarray:
    srgb = oklab_to_srgb(oklab)
    return np.clip(srgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _assign_nearest_chunked(
    pts: np.ndarray,
    centers: np.ndarray,
    chunk_size: int = 32768,
) -> np.ndarray:
    """Assign each point in (N, 3) to nearest center in (K, 3) with low memory."""
    n = pts.shape[0]
    labels = np.empty(n, dtype=np.int64)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sub = pts[start:end]
        dists = np.sum((sub[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels[start:end] = np.argmin(dists, axis=1)
    return labels


def quantize_video_palette(
    oklab_frames: np.ndarray,
    palette_size: int,
    *,
    palette_mode: str = "shared",
    chroma_restore: float = 1.0,
    chroma_percentile: float = 75.0,
    seed: int = 42,
    max_iters: int = 25,
    show_progress: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Quantize video frames (T, H, W, 3) in OKLab space.

    Returns:
        frames_rgb: (T, H, W, 3) uint8 RGB frames
        palettes_rgb:
            - None if palette_size <= 0
            - (K, 3) uint8 if palette_mode == "shared"
            - (T, K, 3) uint8 if palette_mode == "per-frame"
        indices:
            - None if palette_size <= 0
            - (T, H, W) uint8 palette indices
    """
    T, H, W, _ = oklab_frames.shape
    if palette_size <= 0:
        return _oklab_to_uint8(oklab_frames), None, None

    rng = np.random.default_rng(seed)

    if palette_mode == "shared":
        pts = oklab_frames.reshape(-1, 3).astype(np.float32)
        n_total = pts.shape[0]
        # Fit k-means++ on up to 50,000 uniformly sampled pixels for speed
        if n_total > 50_000:
            sel = rng.choice(n_total, size=50_000, replace=False)
            fit_pts = pts[sel]
        else:
            fit_pts = pts
        fit_w = np.ones(fit_pts.shape[0], dtype=np.float32)

        centers, _ = weighted_kmeans_pp(
            fit_pts, fit_w, k=palette_size, rng=rng, max_iters=max_iters
        )
        labels = _assign_nearest_chunked(pts, centers)
        if chroma_restore > 0.0:
            centers = restore_palette_chroma(
                centers,
                pts,
                labels,
                strength=chroma_restore,
                percentile=chroma_percentile,
            )
        palette_rgb = _oklab_to_uint8(centers)
        indices = labels.reshape(T, H, W).astype(np.uint8)
        frames_rgb = palette_rgb[indices]
        return frames_rgb, palette_rgb, indices

    if palette_mode == "per-frame":
        palettes_rgb = np.zeros((T, palette_size, 3), dtype=np.uint8)
        indices = np.zeros((T, H, W), dtype=np.uint8)
        frames_rgb = np.zeros((T, H, W, 3), dtype=np.uint8)
        w_frame = np.ones(H * W, dtype=np.float32)

        pbar = tqdm(
            range(T),
            desc="Quantizing per-frame palettes",
            disable=not show_progress,
            leave=False,
        )
        for t in pbar:
            pts = oklab_frames[t].reshape(-1, 3).astype(np.float32)
            centers, labels = weighted_kmeans_pp(
                pts, w_frame, k=palette_size, rng=rng, max_iters=max_iters
            )
            if chroma_restore > 0.0:
                centers = restore_palette_chroma(
                    centers,
                    pts,
                    labels,
                    strength=chroma_restore,
                    percentile=chroma_percentile,
                )
            pal = _oklab_to_uint8(centers)
            palettes_rgb[t, : len(pal)] = pal
            idx = labels.reshape(H, W).astype(np.uint8)
            indices[t] = idx
            frames_rgb[t] = pal[idx]

        return frames_rgb, palettes_rgb, indices

    raise ValueError(f"Unknown palette mode: {palette_mode!r}")
