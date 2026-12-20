"""Pixelator: Information-adaptive pixel art converter."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from pixelator.color import oklab_to_srgb, srgb_to_oklab
from pixelator.debug import save_debug_outputs
from pixelator.grid import relax_sampling_grid
from pixelator.information import compute_information_map
from pixelator.sampling import quantize_palette, sample_colors


def _has_alpha(image: Image.Image) -> bool:
    """Return True if the PIL image carries an alpha channel or palette transparency."""
    return image.mode in ("RGBA", "LA", "PA") or (
        image.mode == "P" and "transparency" in image.info
    )


def _build_indexed_alpha_image(
    indices: np.ndarray,
    palette_rgb: np.ndarray,
) -> Image.Image:
    """Build a P-mode PIL Image with index 0 marked as transparent."""
    img = Image.fromarray(indices.astype(np.uint8), mode="P")
    flat_pal = np.zeros(256 * 3, dtype=np.uint8)
    n_col = min(len(palette_rgb), 256)
    flat_pal[: n_col * 3] = palette_rgb[:n_col].reshape(-1)
    img.putpalette(flat_pal.tolist())
    img.info["transparency"] = 0
    return img


def pixelate(
    image: Image.Image,
    out_width: int,
    out_height: int,
    palette_size: int = 16,
    *,
    max_iters: int = 40,
    strength: float = 0.35,
    exaggeration: float = 1.0,
    smooth: bool = True,
    smoothness: float = 0.15,
    denoise: bool = True,
    denoise_radius: int = 1,
    info_mode: str = "laplacian",
    sample_mode: str = "kmeans",
    repeat_x: bool = False,
    repeat_y: bool = False,
    max_k: int = 6,
    chroma_restore: float = 1.0,
    chroma_percentile: float = 75.0,
    alpha_threshold: float = 0.5,
    seed: int = 42,
    show_progress: bool = True,
    debug_dir: Path | None = None,
    scale: int = 1,
) -> Image.Image:
    """Convert a PIL image into pixel art.

    If the input has an alpha channel and `1 <= palette_size <= 256`, returns an
    indexed `P`-mode image where index 0 is transparent (`info['transparency'] = 0`).
    """
    has_alpha = _has_alpha(image)
    if has_alpha:
        rgba_img = image.convert("RGBA")
        rgba_arr = np.asarray(rgba_img, dtype=np.float32) / 255.0
        srgb = rgba_arr[..., :3]
        alpha: np.ndarray | None = rgba_arr[..., 3]
        src_for_debug: Image.Image = rgba_img
    else:
        rgb_img = image.convert("RGB")
        srgb = np.asarray(rgb_img, dtype=np.float32) / 255.0
        alpha = None
        src_for_debug = rgb_img

    oklab = srgb_to_oklab(srgb)

    info_map = compute_information_map(
        oklab,
        alpha=alpha,
        mode=info_mode,
        denoise_radius=denoise_radius if denoise else 0,
        exaggeration=exaggeration,
        repeat_x=repeat_x,
        repeat_y=repeat_y,
    )
    xs, ys, cell_info = relax_sampling_grid(
        info_map,
        out_width,
        out_height,
        max_iters=max_iters,
        strength=strength,
        smoothness=smoothness if smooth else 0.0,
        exaggeration=exaggeration,
        repeat_x=repeat_x,
        repeat_y=repeat_y,
        show_progress=show_progress,
    )

    raw_oklab, transparent_mask = sample_colors(
        oklab,
        xs,
        ys,
        cell_info,
        alpha=alpha,
        alpha_threshold=alpha_threshold,
        mode=sample_mode,
        max_k=max_k,
        repeat_x=repeat_x,
        repeat_y=repeat_y,
        seed=seed,
        show_progress=show_progress,
    )

    quantized_oklab, palette_rgb, indices = quantize_palette(
        raw_oklab,
        palette_size,
        transparent_mask=transparent_mask,
        chroma_restore=chroma_restore,
        chroma_percentile=chroma_percentile,
        seed=seed,
    )

    if has_alpha:
        if (
            palette_rgb is not None
            and indices is not None
            and len(palette_rgb) <= 256
        ):
            out_img = _build_indexed_alpha_image(indices, palette_rgb)
        else:
            out_srgb = oklab_to_srgb(quantized_oklab)
            out_rgb = np.clip(out_srgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
            assert transparent_mask is not None
            out_a = np.where(transparent_mask, 0, 255).astype(np.uint8)
            out_rgb[transparent_mask] = 0
            out_rgba = np.concatenate([out_rgb, out_a[..., None]], axis=-1)
            out_img = Image.fromarray(out_rgba, mode="RGBA")
    else:
        out_srgb = oklab_to_srgb(quantized_oklab)
        out_uint8 = np.clip(out_srgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
        out_img = Image.fromarray(out_uint8, mode="RGB")

    if debug_dir is not None:
        save_debug_outputs(
            debug_dir,
            src_for_debug,
            info_map,
            xs,
            ys,
            raw_oklab,
            out_img,
            scale=scale,
        )

    if scale > 1:
        transparency = out_img.info.get("transparency")
        out_img = out_img.resize(
            (out_img.width * scale, out_img.height * scale),
            resample=Image.Resampling.NEAREST,
        )
        if transparency is not None:
            out_img.info["transparency"] = transparency

    return out_img


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pixelator",
        description="Convert a full-scale raster image into information-adaptive pixel art.",
    )
    parser.add_argument("input", type=Path, help="Input raster image path")
    parser.add_argument(
        "-W",
        "--width",
        type=int,
        default=None,
        help="Output width in pixels (auto-calculated from --height if omitted)",
    )
    parser.add_argument(
        "-H",
        "--height",
        type=int,
        default=None,
        help="Output height in pixels (auto-calculated from --width if omitted)",
    )
    parser.add_argument(
        "-K",
        "--colors",
        type=int,
        default=16,
        help="Palette size (0 to disable palette quantization, default: 16)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output image path (calls img.show() if omitted)",
    )
    parser.add_argument(
        "-s",
        "--scale",
        type=int,
        default=1,
        help="Nearest-neighbor output scale factor (default: 1)",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=40,
        help="Max iterations for sampling grid relaxation (default: 40)",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=0.35,
        help="Repulsion strength for grid relaxation (default: 0.35)",
    )
    parser.add_argument(
        "-e",
        "--exaggeration",
        type=float,
        default=1.0,
        help="Global object-scale exaggeration (1.0 = default, >1.0 shrinks low-info background more, 0.0 = uniform grid)",
    )
    parser.add_argument(
        "--no-smooth",
        action="store_true",
        help="Disable grid Laplacian smoothing (default: on)",
    )
    parser.add_argument(
        "--smoothness",
        type=float,
        default=0.15,
        help="Grid Laplacian smoothing weight (default: 0.15)",
    )
    parser.add_argument(
        "--no-denoise",
        action="store_true",
        help="Disable box-blur smoothing before computing information map (default: on)",
    )
    parser.add_argument(
        "--denoise-radius",
        type=int,
        default=1,
        help="Box-blur radius for information map denoising (default: 1)",
    )
    parser.add_argument(
        "--repeat-x",
        action="store_true",
        help="Wrap horizontally (cylindrical topology along X)",
    )
    parser.add_argument(
        "--repeat-y",
        action="store_true",
        help="Wrap vertically (cylindrical topology along Y; combine with --repeat-x for torus)",
    )
    parser.add_argument(
        "--info-mode",
        choices=("laplacian", "edge", "hybrid"),
        default="laplacian",
        help="Information map mode: laplacian (peaks on outlines), edge, or hybrid (default: laplacian)",
    )
    parser.add_argument(
        "--sample-mode",
        choices=("kmeans", "nearest"),
        default="kmeans",
        help="Color sampling strategy per cell (default: kmeans)",
    )
    parser.add_argument(
        "--max-k",
        type=int,
        default=6,
        help="Max local clusters per cell in kmeans mode (default: 6)",
    )
    parser.add_argument(
        "--chroma-restore",
        type=float,
        default=1.0,
        help="Restore OKLch palette chroma toward pre-quantization pixels (0.0 = off, default: 1.0)",
    )
    parser.add_argument(
        "--chroma-percentile",
        type=float,
        default=75.0,
        help="Cluster pixel chroma percentile used as reference for --chroma-restore (default: 75.0)",
    )
    parser.add_argument(
        "--alpha-threshold",
        type=float,
        default=0.5,
        help="Alpha threshold in [0, 1] below which output pixels become transparent index 0 (default: 0.5)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for k-means++ (default: 42)",
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=None,
        help="Optional directory to save debug visualizations (info_map, grid, raw_sampled, compare)",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.scale < 1:
        parser.error("--scale must be >= 1")
    if args.colors < 0:
        parser.error("--colors must be >= 0")
    if args.denoise_radius < 1:
        parser.error("--denoise-radius must be >= 1")
    if args.smoothness < 0.0:
        parser.error("--smoothness must be >= 0.0")
    if args.exaggeration < 0.0:
        parser.error("--exaggeration must be >= 0.0")
    if args.chroma_restore < 0.0:
        parser.error("--chroma-restore must be >= 0.0")
    if not (0.0 <= args.chroma_percentile <= 100.0):
        parser.error("--chroma-percentile must be in [0, 100]")
    if not (0.0 <= args.alpha_threshold <= 1.0):
        parser.error("--alpha-threshold must be in [0, 1]")

    img = Image.open(args.input)
    src_w, src_h = img.size

    if args.width is None and args.height is None:
        parser.error("Specify at least one of -W/--width or -H/--height")
    elif args.width is None:
        out_h = args.height
        out_w = max(1, round(src_w * (out_h / src_h)))
    elif args.height is None:
        out_w = args.width
        out_h = max(1, round(src_h * (out_w / src_w)))
    else:
        out_w = args.width
        out_h = args.height

    if out_w < 1 or out_h < 1:
        parser.error("Output dimensions must be >= 1")

    result = pixelate(
        img,
        out_w,
        out_h,
        palette_size=args.colors,
        max_iters=args.iters,
        strength=args.strength,
        exaggeration=args.exaggeration,
        smooth=not args.no_smooth,
        smoothness=args.smoothness,
        denoise=not args.no_denoise,
        denoise_radius=args.denoise_radius,
        info_mode=args.info_mode,
        sample_mode=args.sample_mode,
        repeat_x=args.repeat_x,
        repeat_y=args.repeat_y,
        max_k=args.max_k,
        chroma_restore=args.chroma_restore,
        chroma_percentile=args.chroma_percentile,
        alpha_threshold=args.alpha_threshold,
        seed=args.seed,
        show_progress=not args.no_progress,
        debug_dir=args.debug_dir,
        scale=args.scale,
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_kwargs = {}
        if result.mode == "P" and "transparency" in result.info:
            save_kwargs["transparency"] = result.info["transparency"]
        result.save(args.output, **save_kwargs)
    else:
        result.show()


if __name__ == "__main__":
    main()
