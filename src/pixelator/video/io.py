"""Video decoding (PyAV) and encoding (GIF, APNG, MP4)."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image
from tqdm import tqdm


@dataclass
class VideoMeta:
    src_width: int
    src_height: int
    src_fps: float
    duration: float
    work_width: int
    work_height: int
    work_fps: float


def load_video_frames(
    path: Path,
    *,
    work_max_dim: int = 256,
    work_max_fps: float = 30.0,
    show_progress: bool = True,
) -> tuple[np.ndarray, VideoMeta]:
    """Decode video frames with optional spatial/temporal pre-resampling via PyAV.

    Returns:
        frames: (T, H, W, 3) uint8 RGB array
        meta: VideoMeta describing source and working dimensions/fps
    """
    container = av.open(str(path))
    try:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        src_w = int(stream.codec_context.width)
        src_h = int(stream.codec_context.height)
        src_fps = float(stream.average_rate) if stream.average_rate else 30.0
        total_src_frames = int(stream.frames) if stream.frames else None

        # Determine working spatial resolution (preserve aspect ratio)
        max_side = max(src_w, src_h)
        if work_max_dim > 0 and max_side > work_max_dim:
            ratio = work_max_dim / float(max_side)
            work_w = max(2, int(round(src_w * ratio)))
            work_h = max(2, int(round(src_h * ratio)))
        else:
            work_w, work_h = src_w, src_h

        # Temporal subsampling step if source fps exceeds work_max_fps
        if work_max_fps > 0.0 and src_fps > work_max_fps * 1.05:
            frame_step = src_fps / work_max_fps
        else:
            frame_step = 1.0

        frames: list[np.ndarray] = []
        next_keep = 0.0
        decoded_count = 0

        pbar = tqdm(
            container.decode(stream),
            total=total_src_frames,
            desc="Decoding video",
            disable=not show_progress,
            leave=False,
        )
        for frame in pbar:
            if decoded_count + 1e-6 >= next_keep:
                rgb_frame = frame.reformat(
                    width=work_w, height=work_h, format="rgb24"
                )
                frames.append(rgb_frame.to_ndarray())
                next_keep += frame_step
            decoded_count += 1

        if not frames:
            raise ValueError(f"No video frames decoded from {path}")

        duration = (
            float(stream.duration * stream.time_base)
            if stream.duration is not None and stream.time_base is not None
            else decoded_count / src_fps
        )
        work_fps = len(frames) / duration if duration > 0 else src_fps

        meta = VideoMeta(
            src_width=src_w,
            src_height=src_h,
            src_fps=src_fps,
            duration=duration,
            work_width=work_w,
            work_height=work_h,
            work_fps=work_fps,
        )
        return np.stack(frames, axis=0), meta
    finally:
        container.close()


def _make_indexed_frame(
    indices: np.ndarray,
    palette_rgb: np.ndarray,
    scale: int,
) -> Image.Image:
    """Create a P-mode PIL Image with an exact RGB palette and optional NN scaling."""
    img = Image.fromarray(indices.astype(np.uint8), mode="P")
    flat_pal = np.zeros(256 * 3, dtype=np.uint8)
    n_col = min(len(palette_rgb), 256)
    flat_pal[: n_col * 3] = palette_rgb[:n_col].reshape(-1)
    img.putpalette(flat_pal.tolist())
    if scale > 1:
        img = img.resize(
            (img.width * scale, img.height * scale),
            resample=Image.Resampling.NEAREST,
        )
    return img


def _make_rgb_frame(rgb: np.ndarray, scale: int) -> Image.Image:
    """Create an RGB PIL Image with optional nearest-neighbor scaling."""
    img = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
    if scale > 1:
        img = img.resize(
            (img.width * scale, img.height * scale),
            resample=Image.Resampling.NEAREST,
        )
    return img


def save_gif(
    indices: np.ndarray,
    shared_palette: np.ndarray,
    path: Path,
    *,
    fps: float,
    scale: int = 1,
    show_progress: bool = True,
) -> None:
    """Save animated GIF using an exact shared palette."""
    path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(10, int(round(1000.0 / fps)))
    pil_frames = [
        _make_indexed_frame(indices[t], shared_palette, scale)
        for t in tqdm(
            range(len(indices)),
            desc="Building GIF frames",
            disable=not show_progress,
            leave=False,
        )
    ]
    pil_frames[0].save(
        path,
        format="GIF",
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        disposal=2,
        optimize=False,
    )


def save_apng(
    frames_rgb: np.ndarray,
    indices: np.ndarray | None,
    palettes: np.ndarray | None,
    path: Path,
    *,
    fps: float,
    scale: int = 1,
    show_progress: bool = True,
) -> None:
    """Save APNG supporting shared palette, per-frame palette, or full RGB."""
    path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(1, int(round(1000.0 / fps)))
    T = len(frames_rgb)
    pil_frames: list[Image.Image] = []

    use_indexed = (
        indices is not None
        and palettes is not None
        and (palettes.shape[-2] <= 256)
    )

    for t in tqdm(
        range(T),
        desc="Building APNG frames",
        disable=not show_progress,
        leave=False,
    ):
        if use_indexed:
            pal = palettes[t] if palettes.ndim == 3 else palettes
            pil_frames.append(_make_indexed_frame(indices[t], pal, scale))
        else:
            pil_frames.append(_make_rgb_frame(frames_rgb[t], scale))

    pil_frames[0].save(
        path,
        format="PNG",
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        disposal=0,
    )


def save_mp4(
    frames_rgb: np.ndarray,
    path: Path,
    *,
    fps: float,
    scale: int = 1,
    time_scale: int = 1,
    show_progress: bool = True,
) -> None:
    """Save full-color MP4 via PyAV with spatial and temporal nearest-neighbor scaling."""
    path.parent.mkdir(parents=True, exist_ok=True)
    T, H, W, _ = frames_rgb.shape
    out_w = W * scale
    out_h = H * scale

    # H.264 yuv420p requires even width and height; edge-pad 1px if odd
    pad_w = out_w % 2
    pad_h = out_h % 2
    enc_w = out_w + pad_w
    enc_h = out_h + pad_h

    out_fps = fps * time_scale
    rate = Fraction(out_fps).limit_denominator(10000)

    container = av.open(str(path), mode="w")
    try:
        stream = container.add_stream("libx264", rate=rate)
        stream.width = enc_w
        stream.height = enc_h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "medium"}

        pbar = tqdm(
            range(T),
            desc="Encoding MP4",
            disable=not show_progress,
            leave=False,
        )
        for t in pbar:
            arr = frames_rgb[t]
            if scale > 1:
                arr = np.repeat(np.repeat(arr, scale, axis=0), scale, axis=1)
            if pad_h or pad_w:
                arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
            arr = np.ascontiguousarray(arr, dtype=np.uint8)

            for _ in range(time_scale):
                video_frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
                for packet in stream.encode(video_frame):
                    container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
