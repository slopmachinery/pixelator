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
@group(0) @binding(1) var<storage, read> a_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> b_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_scalar: array<f32>;

@compute @workgroup_size(16, 16)
fn accum_laplacian(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let diff = a_in[idx] - b_in[idx];
    let w = select(vec4<f32>(1.0, 1.5, 1.5, 0.0), vec4<f32>(1.0, 1.5, 1.5, 1.25), params.has_alpha != 0u);
    let d2 = dot(diff * diff, w);
    out_scalar[idx] = out_scalar[idx] + sqrt(max(d2, 0.0)) * params.scale_weight;
}

@compute @workgroup_size(16, 16)
fn compute_entropy(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let m = a_in[idx];
    let m2 = b_in[idx];
    let v = max(m2 - m * m, vec4<f32>(0.0));
    let w = select(vec4<f32>(1.0, 1.5, 1.5, 0.0), vec4<f32>(1.0, 1.5, 1.5, 1.25), params.has_alpha != 0u);
    out_scalar[idx] = log(1.0 + dot(v, w) * 80.0);
}
