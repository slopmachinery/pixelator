"""sRGB <-> OKLab / OKLch color space conversions (vectorized NumPy)."""

from __future__ import annotations

import numpy as np


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Convert sRGB in [0, 1] to linear RGB in [0, 1]."""
    srgb = np.clip(srgb, 0.0, 1.0)
    return np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power((srgb + 0.055) / 1.055, 2.4),
    )


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Convert linear RGB in [0, 1] to sRGB in [0, 1]."""
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(
        linear <= 0.0031308,
        linear * 12.92,
        1.055 * np.power(linear, 1.0 / 2.4) - 0.055,
    )


def srgb_to_oklab(srgb: np.ndarray) -> np.ndarray:
    """Convert sRGB array (..., 3) in [0, 1] to OKLab (..., 3)."""
    rgb = srgb_to_linear(srgb.astype(np.float32, copy=False))
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]

    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_ = np.cbrt(np.maximum(l, 0.0))
    m_ = np.cbrt(np.maximum(m, 0.0))
    s_ = np.cbrt(np.maximum(s, 0.0))

    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_

    return np.stack([L, a, b_], axis=-1).astype(np.float32)


def oklab_to_srgb(oklab: np.ndarray) -> np.ndarray:
    """Convert OKLab array (..., 3) to sRGB (..., 3) in [0, 1]."""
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

    linear = np.stack([r, g, b_], axis=-1)
    return linear_to_srgb(linear).astype(np.float32)


def oklab_to_oklch(oklab: np.ndarray) -> np.ndarray:
    """Convert OKLab (..., 3) to OKLch (..., 3) with hue in radians."""
    L = oklab[..., 0]
    a = oklab[..., 1]
    b = oklab[..., 2]
    C = np.sqrt(a * a + b * b)
    h = np.arctan2(b, a)
    return np.stack([L, C, h], axis=-1)


def oklch_to_oklab(oklch: np.ndarray) -> np.ndarray:
    """Convert OKLch (..., 3) with hue in radians to OKLab (..., 3)."""
    L = oklch[..., 0]
    C = oklch[..., 1]
    h = oklch[..., 2]
    a = C * np.cos(h)
    b = C * np.sin(h)
    return np.stack([L, a, b], axis=-1)
