// A lightning bolt: glowing line segments added to the lamps' light. Needs
// city_common.wgsl. Uniforms are packed by gpu/bolts.py.

// Members must match gpu/bolts.BOLT_BLOCK (tests/test_uniform_block.py checks).
struct Bolt {
    light: vec4<f32>,  // rgb = linear light, w = width (m)
};

@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(1) @binding(0) var<uniform> bolt: Bolt;

// The glow around the bolt, in widths of its core and at least this many pixels
// of a picture 1080 pixels high.
const GLOW_WIDTHS: f32 = 8.0;
const GLOW_PX: f32 = 12.0;
const GLOW_SHARE: f32 = 0.05;

struct BoltOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) place: vec2<f32>,                         // along and across (px)
    @location(1) @interpolate(flat) size: vec4<f32>,       // x = length, y = core radius, z = glow radius (px), w = brightness
};

@vertex
fn vs_bolt(
    @builtin(vertex_index) vertex_index: u32,
    @location(0) start: vec3<f32>,
    @location(1) end: vec3<f32>,
    @location(2) brightness: f32,
) -> BoltOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
    );
    var out: BoltOut;
    let a = frame.view_proj * vec4<f32>(start, 1.0);
    let b = frame.view_proj * vec4<f32>(end, 1.0);
    if (a.w < 1.0 || b.w < 1.0) {
        out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    let half_view = 0.5 * frame.viewport.xy;
    let from_px = a.xy / a.w * half_view;
    let along = b.xy / b.w * half_view - from_px;
    let length_px = max(length(along), 0.01);
    let direction = along / length_px;
    let width_px = bolt.light.w * frame.camera.w / a.w;
    let core = max(0.5 * width_px, 0.6);
    let glow = max(GLOW_WIDTHS * width_px, GLOW_PX * frame.viewport.y / 1080.0);
    let corner = corners[vertex_index];
    // Glows reach past the ends, where the next segment's takes over.
    let place = vec2<f32>(mix(-glow, length_px + glow, corner.x), corner.y * glow);
    let pixel = from_px + direction * place.x + vec2<f32>(-direction.y, direction.x) * place.y;
    out.clip = vec4<f32>(pixel / half_view, mix(a.z / a.w, b.z / b.w, corner.x), 1.0);
    out.place = place;
    out.size = vec4<f32>(length_px, core, glow, brightness);
    return out;
}

@fragment
fn fs_bolt(in: BoltOut) -> @location(0) vec4<f32> {
    if (is_behind(in.clip.z, textureLoad(depth_tex, vec2<i32>(in.clip.xy), 0))) {
        discard;
    }
    let past = max(max(-in.place.x, in.place.x - in.size.x), 0.0);
    let away = length(vec2<f32>(past, in.place.y));
    let core = clamp(in.size.y - away + 0.5, 0.0, 1.0) * f32(past <= 0.5);
    let falloff = 1.0 - clamp(away / in.size.z, 0.0, 1.0);
    // Segments overlap in their glows, short ones the most: share it out by length.
    let glow = GLOW_SHARE * falloff * falloff * falloff * min(in.size.x / in.size.z, 1.0);
    return vec4<f32>(bolt.light.rgb * in.size.w * (core + glow), 1.0);
}
