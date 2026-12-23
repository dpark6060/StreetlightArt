// Bridges and raised approaches. Needs city_common.wgsl.
//
// Each vertex is a centerline point plus a vector to the deck's edge, so a deck
// keeps the same minimum width as a painted road: half a pixel each side.
// Vertex layout: gpu/deck_buffers.DECK_FLOATS.

struct DeckOut {
    @builtin(position) clip: vec4<f32>,
    // rgb = linear color, w = albedo alpha: 1..2 top (1 + raised share), 0 underside,
    // -1 and down side (-1 - distance below the top).
    @location(0) color_kind: vec4<f32>,
    @location(1) outward: vec2<f32>,
};

struct DeckTargets {
    @location(0) albedo: vec4<f32>,
    @location(1) window: vec4<f32>,
};

@vertex
fn vs_deck(
    @location(0) center: vec3<f32>,
    @location(1) side_half: vec3<f32>,   // xy = vector to the edge (half widths), z = half width (m)
    @location(2) color_kind: vec4<f32>,
) -> DeckOut {
    let pixel_m = length(frame.camera.xyz - center) / frame.camera.w;
    let half_width = max(side_half.z, 0.5 * pixel_m);
    var out: DeckOut;
    out.clip = frame.view_proj * vec4<f32>(center.xy + side_half.xy * half_width, center.z, 1.0);
    out.color_kind = color_kind;
    out.outward = side_half.xy;
    return out;
}

@fragment
fn fs_deck(in: DeckOut) -> DeckTargets {
    var out: DeckTargets;
    out.albedo = in.color_kind;
    out.window = vec4<f32>(0.0);
    if (in.color_kind.w < -0.5) {
        // Which way the side faces, for the pools. The window blur reads alpha as a
        // glow radius, which does nothing here: there is no window light to spread.
        out.window.a = atan2(in.outward.y, in.outward.x);
    }
    return out;
}
