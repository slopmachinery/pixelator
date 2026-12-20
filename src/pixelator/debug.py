"""Debug visualizations for inspecting information maps and relaxed grids."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pixelator.color import oklab_to_srgb


def _checkerboard(width: int, height: int, tile: int = 8) -> Image.Image:
    """Create an RGB checkerboard background for visualizing transparency."""
    y, x = np.mgrid[0:height, 0:width]
    parity = ((x // tile) + (y // tile)) & 1
    bg = np.where(parity[..., None] == 0, 192, 128).astype(np.uint8)
    return Image.fromarray(np.repeat(bg, 3, axis=-1), mode="RGB")


def _to_visual_rgb(img: Image.Image) -> Image.Image:
    """Convert image to RGB, compositing over checkerboard if transparent."""
    if img.mode in ("RGBA", "LA", "PA") or (
        img.mode == "P" and "transparency" in img.info
    ):
        rgba = img.convert("RGBA")
        checker = _checkerboard(rgba.width, rgba.height)
        checker.paste(rgba, (0, 0), rgba)
        return checker
    return img.convert("RGB")


def save_debug_outputs(
    debug_dir: Path,
    source_img: Image.Image,
    info_map: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    raw_oklab: np.ndarray,
    output_img: Image.Image,
    scale: int = 1,
) -> None:
    """Save info_map.png, grid.png, raw_sampled.png, and compare.png into debug_dir."""
    debug_dir.mkdir(parents=True, exist_ok=True)

    # 1. Information density map (99th percentile normalized)
    hi = float(np.percentile(info_map, 99.0)) + 1e-8
    vis = np.clip(info_map / hi, 0.0, 1.0)
    Image.fromarray((vis * 255.0).astype(np.uint8), mode="L").save(
        debug_dir / "info_map.png"
    )

    # 2. Sampling grid overlaid on darkened source image
    bg = _to_visual_rgb(source_img)
    bg_arr = (np.asarray(bg, dtype=np.float32) * 0.55).astype(np.uint8)
    overlay = Image.fromarray(bg_arr, mode="RGB")
    draw = ImageDraw.Draw(overlay)

    H_out, W_out = xs.shape
    src_w, src_h = bg.size
    wx = np.mod(xs, src_w)
    wy = np.mod(ys, src_h)

    # Draw grid segments (skip seam-wrapping jumps across the image)
    for i in range(H_out):
        for j in range(W_out - 1):
            x_a, y_a = float(wx[i, j]), float(wy[i, j])
            x_b, y_b = float(wx[i, j + 1]), float(wy[i, j + 1])
            if abs(x_b - x_a) < 0.5 * src_w and abs(y_b - y_a) < 0.5 * src_h:
                draw.line([(x_a, y_a), (x_b, y_b)], fill=(0, 220, 255), width=1)
    for i in range(H_out - 1):
        for j in range(W_out):
            x_a, y_a = float(wx[i, j]), float(wy[i, j])
            x_b, y_b = float(wx[i + 1, j]), float(wy[i + 1, j])
            if abs(x_b - x_a) < 0.5 * src_w and abs(y_b - y_a) < 0.5 * src_h:
                draw.line([(x_a, y_a), (x_b, y_b)], fill=(0, 220, 255), width=1)
    # Draw sampling points
    for i in range(H_out):
        for j in range(W_out):
            x, y = float(wx[i, j]), float(wy[i, j])
            draw.rectangle([x - 1, y - 1, x + 1, y + 1], fill=(255, 80, 80))

    overlay.save(debug_dir / "grid.png")

    # 3. Pre-palette raw sampled image
    raw_rgb = np.clip(oklab_to_srgb(raw_oklab) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    raw_img = Image.fromarray(raw_rgb, mode="RGB")
    if scale > 1:
        raw_img = raw_img.resize(
            (raw_img.width * scale, raw_img.height * scale),
            resample=Image.Resampling.NEAREST,
        )
    raw_img.save(debug_dir / "raw_sampled.png")

    # 4. Side-by-side comparison: original | nearest-neighbor scaled output (same size)
    out_vis = output_img.resize(
        (src_w, src_h),
        resample=Image.Resampling.NEAREST,
    )
    if output_img.mode == "P" and "transparency" in output_img.info:
        out_vis.info["transparency"] = output_img.info["transparency"]
    out_matched = _to_visual_rgb(out_vis)
    compare = Image.new("RGB", (src_w * 2, src_h))
    compare.paste(bg, (0, 0))
    compare.paste(out_matched, (src_w, 0))
    compare.save(debug_dir / "compare.png")
