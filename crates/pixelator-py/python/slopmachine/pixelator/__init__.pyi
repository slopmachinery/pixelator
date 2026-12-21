from typing import TypedDict

__version__: str

class PixelateResult(TypedDict):
    width: int
    height: int
    has_alpha: bool
    rgba: bytes
    palette_rgb: bytes | None
    indices: bytes | None

class VideoPixelateResult(TypedDict):
    width: int
    height: int
    has_alpha: bool
    frames: list[bytes]
    shared_palette_rgb: bytes | None

def pixelate_rgba(
    src_rgba: bytes,
    in_width: int,
    in_height: int,
    out_width: int,
    out_height: int,
    *,
    colors: int = 16,
    exaggeration: float = 1.0,
    chroma_restore: float = 1.0,
    smooth: bool = True,
    smoothness: float = 0.15,
    denoise: bool = True,
    denoise_radius: int = 1,
    repeat_x: bool = False,
    repeat_y: bool = False,
    nearest: bool = False,
    has_alpha: bool = False,
    alpha_threshold: float = 0.5,
    iters: int = 40,
    strength: float = 0.35,
    max_k: int = 6,
    seed: int = 42,
) -> PixelateResult: ...

def pixelate_video_frames(
    frames: list[bytes],
    in_width: int,
    in_height: int,
    out_width: int,
    out_height: int,
    *,
    colors: int = 16,
    per_frame_palette: bool = False,
    exaggeration: float = 1.0,
    chroma_restore: float = 1.0,
    smooth: bool = True,
    smoothness: float = 0.15,
    denoise: bool = True,
    denoise_radius: int = 1,
    repeat_x: bool = False,
    repeat_y: bool = False,
    repeat_t: bool = False,
    nearest: bool = False,
    has_alpha: bool = False,
    alpha_threshold: float = 0.5,
    iters: int = 30,
    strength: float = 0.35,
    max_k: int = 6,
    seed: int = 42,
) -> VideoPixelateResult: ...

class GpuPixelator:
    def __init__(self) -> None: ...
    def pixelate_rgba(
        self,
        src_rgba: bytes,
        in_width: int,
        in_height: int,
        out_width: int,
        out_height: int,
        *,
        colors: int = 16,
        exaggeration: float = 1.0,
        chroma_restore: float = 1.0,
        smooth: bool = True,
        smoothness: float = 0.15,
        denoise: bool = True,
        denoise_radius: int = 1,
        repeat_x: bool = False,
        repeat_y: bool = False,
        nearest: bool = False,
        has_alpha: bool = False,
        alpha_threshold: float = 0.5,
        iters: int = 40,
        strength: float = 0.35,
        max_k: int = 6,
        seed: int = 42,
    ) -> PixelateResult: ...
    def pixelate_video_frames(
        self,
        frames: list[bytes],
        in_width: int,
        in_height: int,
        out_width: int,
        out_height: int,
        *,
        colors: int = 16,
        per_frame_palette: bool = False,
        exaggeration: float = 1.0,
        chroma_restore: float = 1.0,
        smooth: bool = True,
        smoothness: float = 0.15,
        denoise: bool = True,
        denoise_radius: int = 1,
        repeat_x: bool = False,
        repeat_y: bool = False,
        repeat_t: bool = False,
        nearest: bool = False,
        has_alpha: bool = False,
        alpha_threshold: float = 0.5,
        iters: int = 30,
        strength: float = 0.35,
        max_k: int = 6,
        seed: int = 42,
    ) -> VideoPixelateResult: ...
