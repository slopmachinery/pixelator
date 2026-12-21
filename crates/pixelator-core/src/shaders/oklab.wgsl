struct InfoParams {
    width: u32,
    height: u32,
    radius: u32,
    has_alpha: u32,
    repeat_x: u32,
    repeat_y: u32,
    exaggeration: f32,
    scale_weight: f32,
};

@group(0) @binding(0) var<uniform> params: InfoParams;
@group(0) @binding(1) var<storage, read> src_rgba: array<u32>;
@group(0) @binding(2) var<storage, read_write> oklab_out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> feat_out: array<vec4<f32>>;

fn srgb_to_linear(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.04045) {
        return x / 12.92;
    }
    return pow((x + 0.055) / 1.055, 2.4);
}

fn cbrt_pos(x: f32) -> f32 {
    return pow(max(x, 0.0), 1.0 / 3.0);
}

@compute @workgroup_size(16, 16)
fn srgb_to_oklab_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let packed = src_rgba[idx];
    let r8 = f32(packed & 0xFFu) / 255.0;
    let g8 = f32((packed >> 8u) & 0xFFu) / 255.0;
    let b8 = f32((packed >> 16u) & 0xFFu) / 255.0;
    let a8 = f32((packed >> 24u) & 0xFFu) / 255.0;

    let r = srgb_to_linear(r8);
    let g = srgb_to_linear(g8);
    let b = srgb_to_linear(b8);

    let l = cbrt_pos(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
    let m = cbrt_pos(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
    let s = cbrt_pos(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);

    let L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s;
    let a = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s;
    let b_ = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s;

    let alpha = select(1.0, a8, params.has_alpha != 0u);
    oklab_out[idx] = vec4<f32>(L, a, b_, alpha);

    if (params.has_alpha != 0u) {
        feat_out[idx] = vec4<f32>(L * alpha, a * alpha, b_ * alpha, alpha);
    } else {
        feat_out[idx] = vec4<f32>(L, a, b_, 0.0);
    }
}
