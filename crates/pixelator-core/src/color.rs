//! sRGB <-> Linear RGB <-> OKLab / OKLch color conversions and sRGB gamut check.

#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
pub fn srgb_to_oklab(srgb: [f32; 3]) -> [f32; 3] {
    let r = srgb_to_linear(srgb[0]);
    let g = srgb_to_linear(srgb[1]);
    let b = srgb_to_linear(srgb[2]);

    let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).max(0.0).cbrt();
    let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).max(0.0).cbrt();
    let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).max(0.0).cbrt();

    [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ]
}

#[inline]
pub fn oklab_to_linear_rgb(lab: [f32; 3]) -> [f32; 3] {
    let l_ = lab[0] + 0.3963377774 * lab[1] + 0.2158037573 * lab[2];
    let m_ = lab[0] - 0.1055613458 * lab[1] - 0.0638541728 * lab[2];
    let s_ = lab[0] - 0.0894841775 * lab[1] - 1.2914855480 * lab[2];

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    [
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ]
}

#[inline]
pub fn oklab_to_srgb(lab: [f32; 3]) -> [f32; 3] {
    let lin = oklab_to_linear_rgb(lab);
    [
        linear_to_srgb(lin[0]),
        linear_to_srgb(lin[1]),
        linear_to_srgb(lin[2]),
    ]
}

#[inline]
pub fn oklab_to_u8_rgb(lab: [f32; 3]) -> [u8; 3] {
    let s = oklab_to_srgb(lab);
    [
        (s[0] * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
        (s[1] * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
        (s[2] * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
    ]
}

#[inline]
pub fn oklab_in_srgb_gamut(lab: [f32; 3]) -> bool {
    let lin = oklab_to_linear_rgb(lab);
    const EPS: f32 = 1e-4;
    lin[0] >= -EPS
        && lin[0] <= 1.0 + EPS
        && lin[1] >= -EPS
        && lin[1] <= 1.0 + EPS
        && lin[2] >= -EPS
        && lin[2] <= 1.0 + EPS
}

#[inline]
pub fn oklab_to_oklch(lab: [f32; 3]) -> [f32; 3] {
    let c = lab[1].hypot(lab[2]);
    let h = lab[2].atan2(lab[1]);
    [lab[0], c, h]
}

#[inline]
pub fn oklch_to_oklab(lch: [f32; 3]) -> [f32; 3] {
    [lch[0], lch[1] * lch[2].cos(), lch[1] * lch[2].sin()]
}
