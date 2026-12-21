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
@group(0) @binding(1) var<storage, read> blur_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> blur_out: array<vec4<f32>>;

fn wrap_or_clamp(idx: i32, len: i32, repeat: u32) -> u32 {
    if (repeat != 0u) {
        let m = idx % len;
        return u32(select(m, m + len, m < 0));
    }
    return u32(clamp(idx, 0, len - 1));
}

@compute @workgroup_size(16, 16)
fn box_blur_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let w = i32(params.width);
    let r = i32(params.radius);
    let row = gid.y * params.width;
    var acc = vec4<f32>(0.0);
    let x0 = i32(gid.x);
    for (var dx = -r; dx <= r; dx = dx + 1) {
        let sx = wrap_or_clamp(x0 + dx, w, params.repeat_x);
        acc = acc + blur_in[row + sx];
    }
    blur_out[row + gid.x] = acc / f32(2 * r + 1);
}

@compute @workgroup_size(16, 16)
fn box_blur_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let h = i32(params.height);
    let r = i32(params.radius);
    var acc = vec4<f32>(0.0);
    let y0 = i32(gid.y);
    for (var dy = -r; dy <= r; dy = dy + 1) {
        let sy = wrap_or_clamp(y0 + dy, h, params.repeat_y);
        acc = acc + blur_in[sy * params.width + gid.x];
    }
    blur_out[gid.y * params.width + gid.x] = acc / f32(2 * r + 1);
}

@compute @workgroup_size(16, 16)
fn square_feat(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let v = blur_in[idx];
    blur_out[idx] = v * v;
}
