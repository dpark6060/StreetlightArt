// Stars fixed in the sky, as soft dots. Needs city_common.wgsl. Built by
// gpu/night_sky.build_sky_stars.

@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(1) @binding(0) var clouds_tex: texture_2d<f32>;

// Width (standard deviation) of a star's dot in a picture 1080 pixels high, and the
// least that still moves smoothly from pixel to pixel.
const STAR_WIDTH: f32 = 0.65;
const MIN_WIDTH: f32 = 0.5;
// How far a dot is drawn, in widths.
const REACH: f32 = 4.0;

struct StarOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) across: vec2<f32>,  // from the star's middle, in widths
    @location(1) @interpolate(flat) light: vec3<f32>,
};

@vertex
fn vs_sky_star(
    @builtin(vertex_index) vertex_index: u32,
    @location(0) dir_radius: vec4<f32>,  // xyz = unit direction, w = size, 1 is normal
    @location(1) light: vec3<f32>,
) -> StarOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    var out: StarOut;
    // A direction, not a place: w = 0 leaves out where the camera is.
    let end = frame.view_proj * vec4<f32>(dir_radius.xyz, 0.0);
    if (end.w <= 0.0) {
        out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    let width = max(STAR_WIDTH * dir_radius.w * frame.viewport.y / 1080.0, MIN_WIDTH);
    out.across = corners[vertex_index] * REACH;
    out.clip = vec4<f32>(end.xy / end.w + out.across * width * 2.0 / frame.viewport.xy, 0.0, 1.0);
    out.light = light * frame.viewport.w;
    return out;
}

fn star_light(in: StarOut) -> vec3<f32> {
    if (textureLoad(depth_tex, vec2<i32>(in.clip.xy), 0) > SKY_DEPTH) {
        discard;
    }
    return in.light * exp(-0.5 * dot(in.across, in.across));
}

@fragment
fn fs_sky_star(in: StarOut) -> @location(0) vec4<f32> {
    return vec4<f32>(star_light(in), 1.0);
}

@fragment
fn fs_sky_star_clouded(in: StarOut) -> @location(0) vec4<f32> {
    let clear = 1.0 - textureLoad(clouds_tex, vec2<i32>(in.clip.xy), 0).a;
    return vec4<f32>(star_light(in) * clear, 1.0);
}
