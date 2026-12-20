"""Pixelator Video: 3D spatiotemporal information-adaptive video pixelation CLI."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pixelator.color import srgb_to_oklab
from pixelator.video.grid3d import relax_sampling_grid_3d
from pixelator.video.information3d import compute_information_map_3d
from pixelator.video.io import load_video_frames, save_apng, save_gif, save_mp4
from pixelator.video.sampling3d import quantize_video_palette, sample_colors_3d


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pixelator-video",
        description=(
            "Convert a video into 3D spatiotemporal information-adaptive pixel art "
            "(supports GIF, APNG, and MP4 output)."
        ),
    )
    parser.add_argument("input", type=Path, help="Input video path")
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
        "--fps",
        type=float,
        default=10.0,
        help="Target pixel-art framerate (default: 10.0)",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=None,
        help="Explicit output frame count (overrides duration * --fps)",
    )
    parser.add_argument(
        "-K",
        "--colors",
        type=int,
        default=16,
        help="Palette size (0 to disable palette quantization for APNG/MP4, default: 16)",
    )
    parser.add_argument(
        "--palette-mode",
        choices=("shared", "per-frame"),
        default="shared",
        help="Palette calculation mode: shared (global) or per-frame (default: shared)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output path (.gif, .png/.apng, or .mp4)",
    )
    parser.add_argument(
        "-s",
        "--scale",
        type=int,
        default=1,
        help="Spatial nearest-neighbor scale factor (default: 1)",
    )
    parser.add_argument(
        "--time-scale",
        type=int,
        default=1,
        help="Temporal nearest-neighbor upscale factor for MP4 output (default: 1)",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=30,
        help="Max iterations for 3D sampling grid relaxation (default: 30)",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=0.35,
        help="Repulsion strength for 3D grid relaxation (default: 0.35)",
    )
    parser.add_argument(
        "-e",
        "--exaggeration",
        type=float,
        default=1.0,
        help="Global scale exaggeration (1.0 = default, >1.0 more extreme, 0.0 = uniform)",
    )
    parser.add_argument(
        "--time-exaggeration",
        type=float,
        default=0.0,
        help="Independent exaggeration for the time axis (default: 0.0 = uniform time)",
    )
    parser.add_argument(
        "--no-smooth",
        action="store_true",
        help="Disable 3D grid Laplacian smoothing (default: on)",
    )
    parser.add_argument(
        "--smoothness",
        type=float,
        default=0.15,
        help="3D grid Laplacian smoothing weight (default: 0.15)",
    )
    parser.add_argument(
        "--no-denoise",
        action="store_true",
        help="Disable box-blur smoothing before computing 3D info map (default: on)",
    )
    parser.add_argument(
        "--denoise-radius",
        type=int,
        default=1,
        help="Box-blur radius for 3D info map denoising (default: 1)",
    )
    parser.add_argument(
        "--repeat-x",
        action="store_true",
        help="Wrap horizontally (periodic along X)",
    )
    parser.add_argument(
        "--repeat-y",
        action="store_true",
        help="Wrap vertically (periodic along Y)",
    )
    parser.add_argument(
        "--repeat-t",
        action="store_true",
        help="Wrap temporally (seamless time loop along T)",
    )
    parser.add_argument(
        "--info-mode",
        choices=("laplacian", "edge", "hybrid"),
        default="laplacian",
        help="Information map mode (default: laplacian)",
    )
    parser.add_argument(
        "--temporal-info",
        action="store_true",
        help="Include temporal neighbors (motion) in the information map (default: off, per-frame 2D)",
    )
    parser.add_argument(
        "--sample-mode",
        choices=("kmeans", "nearest"),
        default="kmeans",
        help="Color sampling strategy per cell (default: kmeans)",
    )
    parser.add_argument(
        "--temporal-sample",
        action="store_true",
        help="Pool colors across temporal cell [t0, t1) instead of nearest single frame (default: off)",
    )
    parser.add_argument(
        "--max-k",
        type=int,
        default=6,
        help="Max local clusters per 3D cell in kmeans mode (default: 6)",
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
        "--work-max-dim",
        type=int,
        default=256,
        help="Max spatial dimension for internal pre-resampling (0 = full res, default: 256)",
    )
    parser.add_argument(
        "--work-max-fps",
        type=float,
        default=30.0,
        help="Max input fps for internal pre-resampling (0 = full fps, default: 30.0)",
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
        help="Optional directory to save debug outputs (resampled.mp4)",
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

    suffix = args.output.suffix.lower()
    if suffix not in (".gif", ".png", ".apng", ".mp4"):
        parser.error(
            f"Unsupported output format {suffix!r}. Use .gif, .png, .apng, or .mp4"
        )
    if args.scale < 1:
        parser.error("--scale must be >= 1")
    if args.time_scale < 1:
        parser.error("--time-scale must be >= 1")
    if args.time_scale > 1 and suffix != ".mp4":
        parser.error("--time-scale > 1 is only supported for .mp4 output")
    if args.fps <= 0.0:
        parser.error("--fps must be > 0")
    if args.colors < 0:
        parser.error("--colors must be >= 0")
    if args.denoise_radius < 1:
        parser.error("--denoise-radius must be >= 1")
    if args.smoothness < 0.0:
        parser.error("--smoothness must be >= 0.0")
    if args.exaggeration < 0.0:
        parser.error("--exaggeration must be >= 0.0")
    if args.time_exaggeration < 0.0:
        parser.error("--time-exaggeration must be >= 0.0")
    if args.chroma_restore < 0.0:
        parser.error("--chroma-restore must be >= 0.0")
    if not (0.0 <= args.chroma_percentile <= 100.0):
        parser.error("--chroma-percentile must be in [0, 100]")
    if args.width is None and args.height is None:
        parser.error("Specify at least one of -W/--width or -H/--height")

    if suffix == ".gif":
        if args.palette_mode != "shared":
            parser.error("GIF output only supports --palette-mode shared")
        if args.colors < 1 or args.colors > 256:
            parser.error("GIF output requires -K/--colors between 1 and 256")

    show_progress = not args.no_progress

    # Ensure working resolution is at least 2x output size if work_max_dim is auto-capped
    work_max_dim = args.work_max_dim
    if work_max_dim > 0:
        req_dim = max(args.width or 0, args.height or 0)
        work_max_dim = max(work_max_dim, req_dim * 2)

    work_max_fps = args.work_max_fps
    if work_max_fps > 0.0:
        work_max_fps = max(work_max_fps, args.fps * 2.0)

    frames_u8, meta = load_video_frames(
        args.input,
        work_max_dim=work_max_dim,
        work_max_fps=work_max_fps,
        show_progress=show_progress,
    )

    if args.debug_dir is not None:
        save_mp4(
            frames_u8,
            args.debug_dir / "resampled.mp4",
            fps=meta.work_fps,
            scale=1,
            time_scale=1,
            show_progress=show_progress,
        )

    if args.width is None:
        out_h = args.height
        out_w = max(1, round(meta.src_width * (out_h / meta.src_height)))
    elif args.height is None:
        out_w = args.width
        out_h = max(1, round(meta.src_height * (out_w / meta.src_width)))
    else:
        out_w = args.width
        out_h = args.height

    if args.frames is not None:
        out_t = args.frames
        out_fps = out_t / meta.duration if meta.duration > 0 else args.fps
    else:
        out_t = max(1, round(meta.duration * args.fps))
        out_fps = args.fps

    if out_w < 1 or out_h < 1 or out_t < 1:
        parser.error("Output dimensions and frame count must be >= 1")

    # Convert working video volume to OKLab
    oklab_vol = srgb_to_oklab(frames_u8.astype(np.float32) / 255.0)
    del frames_u8

    info_exag = (
        args.time_exaggeration
        if args.exaggeration == 0.0 and args.time_exaggeration > 0.0
        else args.exaggeration
    )
    info_vol = compute_information_map_3d(
        oklab_vol,
        mode=args.info_mode,
        denoise_radius=args.denoise_radius if not args.no_denoise else 0,
        temporal=args.temporal_info,
        exaggeration=info_exag,
        repeat_x=args.repeat_x,
        repeat_y=args.repeat_y,
        repeat_t=args.repeat_t,
    )

    ts, ys, xs, cell_info = relax_sampling_grid_3d(
        info_vol,
        out_t,
        out_h,
        out_w,
        max_iters=args.iters,
        strength=args.strength,
        smoothness=args.smoothness if not args.no_smooth else 0.0,
        exaggeration=args.exaggeration,
        time_exaggeration=args.time_exaggeration,
        repeat_t=args.repeat_t,
        repeat_y=args.repeat_y,
        repeat_x=args.repeat_x,
        show_progress=show_progress,
    )
    del info_vol

    raw_oklab = sample_colors_3d(
        oklab_vol,
        ts,
        ys,
        xs,
        cell_info,
        mode=args.sample_mode,
        max_k=args.max_k,
        temporal=args.temporal_sample,
        repeat_t=args.repeat_t,
        repeat_y=args.repeat_y,
        repeat_x=args.repeat_x,
        seed=args.seed,
        show_progress=show_progress,
    )
    del oklab_vol

    frames_rgb, palettes_rgb, indices = quantize_video_palette(
        raw_oklab,
        args.colors,
        palette_mode=args.palette_mode,
        chroma_restore=args.chroma_restore,
        chroma_percentile=args.chroma_percentile,
        seed=args.seed,
        show_progress=show_progress,
    )

    if suffix == ".gif":
        assert indices is not None and palettes_rgb is not None
        save_gif(
            indices,
            palettes_rgb,
            args.output,
            fps=out_fps,
            scale=args.scale,
            show_progress=show_progress,
        )
    elif suffix in (".png", ".apng"):
        save_apng(
            frames_rgb,
            indices,
            palettes_rgb,
            args.output,
            fps=out_fps,
            scale=args.scale,
            show_progress=show_progress,
        )
    else:  # .mp4
        save_mp4(
            frames_rgb,
            args.output,
            fps=out_fps,
            scale=args.scale,
            time_scale=args.time_scale,
            show_progress=show_progress,
        )


if __name__ == "__main__":
    main()
