// The ripples each texel of the smaller textures shows, read once for all the lamps
// that overlap there and for the fast mirror. Needs city_common.wgsl and city_waves.wgsl.

@group(0) @binding(1) var scene_depth: texture_depth_2d;
@group(0) @binding(2) var scene_albedo: texture_2d<f32>;

@vertex
fn vs_ripples(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    let corner = vec2<f32>(f32((vertex_index << 1u) & 2u), f32(vertex_index & 2u));
    return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
}

// Slope (xy) and its spread (z), which is 0 where there is no water.
@fragment
fn fs_ripples(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = get_texel_pixel(vec2<i32>(frag.xy));
    if (textureLoad(scene_albedo, pixel, 0).a != WATER_SURFACE) {
        return vec4<f32>(0.0);
    }
    let world = world_from_depth(
        vec2<f32>(pixel) + 0.5, textureLoad(scene_depth, pixel, 0));
    let ripples = read_ripples(world, water.gains.w);
    return vec4<f32>(ripples.slope, ripples.spread, 0.0);
}
