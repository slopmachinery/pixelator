"""Information-adaptive pixel art engine (Rust + Rayon CPU + wgpu GPU)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from ._native import GpuPixelator, pixelate_rgba, pixelate_video_frames

if TYPE_CHECKING:
    from PIL import Image as PILImage

__version__ = "0.1.1"
__all__ = [
    "__version__",
    "Pixelator",
    "GpuPixelator",
    "pixelate_rgba",
    "pixelate_video_frames",
    "pixelate_image",
    "pixelate_video_images",
]


def _import_pillow():
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "Pillow is required for Image.Image helpers. "
            'Install it with: pip install "slopmachine-pixelator[pillow]"'
        ) from exc
    return Image


def _has_alpha(image: PILImage.Image) -> bool:
    return image.mode in ("RGBA", "LA", "PA") or (
        image.mode == "P" and "transparency" in image.info
    )


def _resolve_size(
    src_w: int,
    src_h: int,
    width: int | None,
    height: int | None,
) -> tuple[int, int]:
    if width is None and height is None:
        raise ValueError("Specify at least one of width or height")
    if width is None:
        assert height is not None
        out_h = height
        out_w = max(1, round(src_w * (out_h / src_h)))
    elif height is None:
        out_w = width
        out_h = max(1, round(src_h * (out_w / src_w)))
    else:
        out_w = width
        out_h = height
    if out_w < 1 or out_h < 1:
        raise ValueError("Output dimensions must be >= 1")
    return out_w, out_h


def _result_to_pil(res: dict, scale: int) -> PILImage.Image:
    Image = _import_pillow()
    w = int(res["width"])
    h = int(res["height"])
    has_alpha = bool(res["has_alpha"])
    palette_rgb = res["palette_rgb"]
    indices = res["indices"]

    if (
        has_alpha
        and palette_rgb is not None
        and indices is not None
        and len(palette_rgb) <= 256 * 3
    ):
        img = Image.frombytes("P", (w, h), indices)
        padded_pal = bytes(palette_rgb) + bytes(256 * 3 - len(palette_rgb))
        img.putpalette(padded_pal)
        img.info["transparency"] = 0
    else:
        rgba_img = Image.frombytes("RGBA", (w, h), res["rgba"])
        img = rgba_img if has_alpha else rgba_img.convert("RGB")

    if scale > 1:
        transparency = img.info.get("transparency")
        img = img.resize(
            (img.width * scale, img.height * scale),
            resample=Image.Resampling.NEAREST,
        )
        if transparency is not None:
            img.info["transparency"] = transparency
    return img


def pixelate_image(
    image: PILImage.Image,
    width: int | None = None,
    height: int | None = None,
    *,
    colors: int = 16,
    scale: int = 1,
    exaggeration: float = 1.0,
    chroma_restore: float = 1.0,
    smooth: bool = True,
    smoothness: float = 0.15,
    denoise: bool = True,
    denoise_radius: int = 1,
    repeat_x: bool = False,
    repeat_y: bool = False,
    nearest: bool = False,
    alpha_threshold: float = 0.5,
    iters: int = 40,
    strength: float = 0.35,
    max_k: int = 6,
    seed: int = 42,
    gpu: GpuPixelator | bool = False,
) -> PILImage.Image:
    """Pixelate a ``PIL.Image.Image`` and return a ``PIL.Image.Image``.

    Requires the optional ``pillow`` dependency. If the input has an alpha
    channel and ``1 <= colors <= 256``, returns an indexed ``P``-mode image
    with transparent index ``0`` (``img.info["transparency"] == 0``).
    Pass an existing ``GpuPixelator`` instance to ``gpu`` to reuse the GPU device.
    """
    _import_pillow()
    if scale < 1:
        raise ValueError("scale must be >= 1")

    has_alpha = _has_alpha(image)
    rgba_img = image.convert("RGBA")
    src_w, src_h = rgba_img.size
    out_w, out_h = _resolve_size(src_w, src_h, width, height)
    raw = rgba_img.tobytes()

    kwargs = dict(
        colors=colors,
        exaggeration=exaggeration,
        chroma_restore=chroma_restore,
        smooth=smooth,
        smoothness=smoothness,
        denoise=denoise,
        denoise_radius=denoise_radius,
        repeat_x=repeat_x,
        repeat_y=repeat_y,
        nearest=nearest,
        has_alpha=has_alpha,
        alpha_threshold=alpha_threshold,
        iters=iters,
        strength=strength,
        max_k=max_k,
        seed=seed,
    )

    if isinstance(gpu, GpuPixelator):
        res = gpu.pixelate_rgba(raw, src_w, src_h, out_w, out_h, **kwargs)
    elif gpu:
        res = GpuPixelator().pixelate_rgba(raw, src_w, src_h, out_w, out_h, **kwargs)
    else:
        res = pixelate_rgba(raw, src_w, src_h, out_w, out_h, **kwargs)

    return _result_to_pil(res, scale)


def pixelate_video_images(
    frames: Sequence[PILImage.Image],
    width: int | None = None,
    height: int | None = None,
    *,
    colors: int = 16,
    per_frame_palette: bool = False,
    scale: int = 1,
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
    alpha_threshold: float = 0.5,
    iters: int = 30,
    strength: float = 0.35,
    max_k: int = 6,
    seed: int = 42,
    gpu: GpuPixelator | bool = False,
) -> list[PILImage.Image]:
    """Pixelate a sequence of same-sized ``PIL.Image.Image`` frames."""
    Image = _import_pillow()
    if scale < 1:
        raise ValueError("scale must be >= 1")
    if not frames:
        return []

    has_alpha = any(_has_alpha(f) for f in frames)
    rgba_frames = [f.convert("RGBA") for f in frames]
    src_w, src_h = rgba_frames[0].size
    for idx, f in enumerate(rgba_frames[1:], start=1):
        if f.size != (src_w, src_h):
            raise ValueError(
                f"Frame {idx} size {f.size} does not match frame 0 size {(src_w, src_h)}"
            )

    out_w, out_h = _resolve_size(src_w, src_h, width, height)
    raw_list = [f.tobytes() for f in rgba_frames]

    kwargs = dict(
        colors=colors,
        per_frame_palette=per_frame_palette,
        exaggeration=exaggeration,
        chroma_restore=chroma_restore,
        smooth=smooth,
        smoothness=smoothness,
        denoise=denoise,
        denoise_radius=denoise_radius,
        repeat_x=repeat_x,
        repeat_y=repeat_y,
        repeat_t=repeat_t,
        nearest=nearest,
        has_alpha=has_alpha,
        alpha_threshold=alpha_threshold,
        iters=iters,
        strength=strength,
        max_k=max_k,
        seed=seed,
    )

    if isinstance(gpu, GpuPixelator):
        res = gpu.pixelate_video_frames(raw_list, src_w, src_h, out_w, out_h, **kwargs)
    elif gpu:
        res = GpuPixelator().pixelate_video_frames(
            raw_list, src_w, src_h, out_w, out_h, **kwargs
        )
    else:
        res = pixelate_video_frames(raw_list, src_w, src_h, out_w, out_h, **kwargs)

    rw = int(res["width"])
    rh = int(res["height"])
    out_images: list[PILImage.Image] = []
    for raw_frame in res["frames"]:
        img = Image.frombytes("RGBA", (rw, rh), raw_frame)
        if not has_alpha:
            img = img.convert("RGB")
        if scale > 1:
            img = img.resize(
                (img.width * scale, img.height * scale),
                resample=Image.Resampling.NEAREST,
            )
        out_images.append(img)
    return out_images


class Pixelator:
    """High-level pixelator holding a reusable CPU or wgpu GPU backend.

    Example::

        from PIL import Image
        from slopmachine.pixelator import Pixelator

        px = Pixelator(gpu=True)
        out = px.pixelate_image(Image.open("demo_source.jpg"), width=64, colors=16, scale=8)
    """

    def __init__(self, *, gpu: bool = False) -> None:
        self._gpu: GpuPixelator | None = GpuPixelator() if gpu else None

    @property
    def gpu(self) -> bool:
        return self._gpu is not None

    def pixelate_rgba(
        self,
        src_rgba: bytes,
        in_width: int,
        in_height: int,
        out_width: int,
        out_height: int,
        **kwargs,
    ) -> dict:
        if self._gpu is not None:
            return self._gpu.pixelate_rgba(
                src_rgba, in_width, in_height, out_width, out_height, **kwargs
            )
        return pixelate_rgba(
            src_rgba, in_width, in_height, out_width, out_height, **kwargs
        )

    def pixelate_video_frames(
        self,
        frames: list[bytes],
        in_width: int,
        in_height: int,
        out_width: int,
        out_height: int,
        **kwargs,
    ) -> dict:
        if self._gpu is not None:
            return self._gpu.pixelate_video_frames(
                frames, in_width, in_height, out_width, out_height, **kwargs
            )
        return pixelate_video_frames(
            frames, in_width, in_height, out_width, out_height, **kwargs
        )

    def pixelate_image(
        self,
        image: PILImage.Image,
        width: int | None = None,
        height: int | None = None,
        *,
        colors: int = 16,
        scale: int = 1,
        exaggeration: float = 1.0,
        chroma_restore: float = 1.0,
        smooth: bool = True,
        smoothness: float = 0.15,
        denoise: bool = True,
        denoise_radius: int = 1,
        repeat_x: bool = False,
        repeat_y: bool = False,
        nearest: bool = False,
        alpha_threshold: float = 0.5,
        iters: int = 40,
        strength: float = 0.35,
        max_k: int = 6,
        seed: int = 42,
    ) -> PILImage.Image:
        return pixelate_image(
            image,
            width,
            height,
            colors=colors,
            scale=scale,
            exaggeration=exaggeration,
            chroma_restore=chroma_restore,
            smooth=smooth,
            smoothness=smoothness,
            denoise=denoise,
            denoise_radius=denoise_radius,
            repeat_x=repeat_x,
            repeat_y=repeat_y,
            nearest=nearest,
            alpha_threshold=alpha_threshold,
            iters=iters,
            strength=strength,
            max_k=max_k,
            seed=seed,
            gpu=self._gpu if self._gpu is not None else False,
        )

    def pixelate_video_images(
        self,
        frames: Sequence[PILImage.Image],
        width: int | None = None,
        height: int | None = None,
        *,
        colors: int = 16,
        per_frame_palette: bool = False,
        scale: int = 1,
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
        alpha_threshold: float = 0.5,
        iters: int = 30,
        strength: float = 0.35,
        max_k: int = 6,
        seed: int = 42,
    ) -> list[PILImage.Image]:
        return pixelate_video_images(
            frames,
            width,
            height,
            colors=colors,
            per_frame_palette=per_frame_palette,
            scale=scale,
            exaggeration=exaggeration,
            chroma_restore=chroma_restore,
            smooth=smooth,
            smoothness=smoothness,
            denoise=denoise,
            denoise_radius=denoise_radius,
            repeat_x=repeat_x,
            repeat_y=repeat_y,
            repeat_t=repeat_t,
            nearest=nearest,
            alpha_threshold=alpha_threshold,
            iters=iters,
            strength=strength,
            max_k=max_k,
            seed=seed,
            gpu=self._gpu if self._gpu is not None else False,
        )
