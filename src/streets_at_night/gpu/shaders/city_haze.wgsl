// Atmospheric shimmer of lights: rendering/heat_haze.py's layered turbulence,
// sampled at each light instead of each pixel. Needs city_common.wgsl. Layout
// of Haze must match gpu/haze_buffers.pack_haze.

struct Haze {
    strength: vec4<f32>,               // x = shift at full strength (px, 0 = off), y = distance from no shift to full (m), z = distance exponent, w = layer count
    scale: vec4<f32>,                  // x = reference px per output px, y = tile side (reference px), z = distance the shift starts at (m)
    layers: array<vec4<f32>, 8>,       // xy = how far the wind has slid the tile (reference px), z = weight
};

@group(1) @binding(0) var<uniform> haze: Haze;
@group(1) @binding(1) var haze_sampler: sampler;
@group(1) @binding(2) var haze_tiles: texture_2d_array<f32>;

// How far the air shifts a light on screen, in output pixels (y down).
fn light_shimmer(ndc: vec2<f32>, distance: f32) -> vec2<f32> {
    if (haze.strength.x <= 0.0) {
        return vec2<f32>(0.0);
    }
    let pixel = vec2<f32>((ndc.x + 1.0) * 0.5, (1.0 - ndc.y) * 0.5) * frame.viewport.xy;
    var noise = vec2<f32>(0.0);
    for (var i = 0; i < i32(haze.strength.w); i = i + 1) {
        let uv = (pixel * haze.scale.x + haze.layers[i].xy) / haze.scale.y;
        noise += haze.layers[i].z * textureSampleLevel(haze_tiles, haze_sampler, uv, i, 0.0).xy;
    }
    let reach = pow(clamp((distance - haze.scale.z) / haze.strength.y, 0.0, 1.0), haze.strength.z);
    // The CPU warp reads each pixel from p + noise, which moves the picture by -noise.
    return -noise * haze.strength.x * reach;
}
