"""Information-adaptive pixel art engine (Rust + Rayon CPU + wgpu GPU)."""

from ._native import GpuPixelator, pixelate_rgba, pixelate_video_frames

__version__ = "0.1.0"
__all__ = [
    "__version__",
    "GpuPixelator",
    "pixelate_rgba",
    "pixelate_video_frames",
]
