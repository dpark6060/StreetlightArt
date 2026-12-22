// Ground pools as deferred decals. Needs city_common.wgsl + pool_falloff.wgsl.
//
// Each pooled light draws the front faces of a box around its pool: the pool
// square, from below to above the ground at the light (b.z), tall enough
// (b.w each way) for the steepest terrain to stay inside it. Every covered
// pixel reconstructs its world position from the scene depth and is lit only
// if the surface there is ground (albedo alpha 1, written by the terrain), so
// pools never paint onto walls or roofs in front of them. Front faces only:
// each pixel is lit once. Pools accumulate additively; the soft knee is
// applied to the sum in the composite pass.

@group(0) @binding(1) var scene_depth: texture_depth_2d;
@group(0) @binding(2) var scene_albedo: texture_2d<f32>;

struct DecalOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) pos_kind: vec4<f32>,
    @location(1) color_peak: vec4<f32>,
    @location(2) a: vec4<f32>,
    @location(3) b: vec4<f32>,
};

fn pool_reach(light: PoolLight) -> f32 {
    if (light.pos_kind.w == 3.0) {
        return light.a.z;  // directional cone length
    }
    return light.a.x;      // pool radius
}

// Unit box corner for a vertex: two triangles per face, counter-clockwise seen
// from outside.
fn box_corner(vertex_index: u32) -> vec3<f32> {
    var corners = array<vec3<f32>, 36>(
        vec3<f32>(-1.0, -1.0, 1.0), vec3<f32>(1.0, -1.0, 1.0), vec3<f32>(1.0, 1.0, 1.0),
        vec3<f32>(-1.0, -1.0, 1.0), vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(-1.0, 1.0, 1.0),
        vec3<f32>(-1.0, -1.0, -1.0), vec3<f32>(-1.0, 1.0, -1.0), vec3<f32>(1.0, 1.0, -1.0),
        vec3<f32>(-1.0, -1.0, -1.0), vec3<f32>(1.0, 1.0, -1.0), vec3<f32>(1.0, -1.0, -1.0),
        vec3<f32>(1.0, -1.0, -1.0), vec3<f32>(1.0, 1.0, -1.0), vec3<f32>(1.0, 1.0, 1.0),
        vec3<f32>(1.0, -1.0, -1.0), vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(1.0, -1.0, 1.0),
        vec3<f32>(-1.0, -1.0, -1.0), vec3<f32>(-1.0, -1.0, 1.0), vec3<f32>(-1.0, 1.0, 1.0),
        vec3<f32>(-1.0, -1.0, -1.0), vec3<f32>(-1.0, 1.0, 1.0), vec3<f32>(-1.0, 1.0, -1.0),
        vec3<f32>(-1.0, 1.0, -1.0), vec3<f32>(-1.0, 1.0, 1.0), vec3<f32>(1.0, 1.0, 1.0),
        vec3<f32>(-1.0, 1.0, -1.0), vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(1.0, 1.0, -1.0),
        vec3<f32>(-1.0, -1.0, -1.0), vec3<f32>(1.0, -1.0, -1.0), vec3<f32>(1.0, -1.0, 1.0),
        vec3<f32>(-1.0, -1.0, -1.0), vec3<f32>(1.0, -1.0, 1.0), vec3<f32>(-1.0, -1.0, 1.0),
    );
    return corners[vertex_index];
}

@vertex
fn vs_decal(
    @builtin(vertex_index) vertex_index: u32,
    @location(0) pos_kind: vec4<f32>,
    @location(1) color_peak: vec4<f32>,
    @location(2) a: vec4<f32>,
    @location(3) b: vec4<f32>,
) -> DecalOut {
    let light = PoolLight(pos_kind, color_peak, a, b);
    let corner = box_corner(vertex_index);
    let world = vec3<f32>(pos_kind.xy + corner.xy * pool_reach(light), b.z + corner.z * b.w);
    var out: DecalOut;
    out.clip = frame.view_proj * vec4<f32>(world, 1.0);
    out.pos_kind = pos_kind;
    out.color_peak = color_peak;
    out.a = a;
    out.b = b;
    return out;
}

@fragment
fn fs_decal(in: DecalOut) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(in.clip.xy);
    let depth = textureLoad(scene_depth, pixel, 0);
    if (depth >= 1.0 || textureLoad(scene_albedo, pixel, 0).a < 0.5) {
        discard;
    }
    let world = world_from_depth(in.clip.xy, depth);
    let light = PoolLight(in.pos_kind, in.color_peak, in.a, in.b);
    let value = in.color_peak.w * pool_falloff(light, world.xy);
    return vec4<f32>(in.color_peak.rgb * value, 1.0);
}
