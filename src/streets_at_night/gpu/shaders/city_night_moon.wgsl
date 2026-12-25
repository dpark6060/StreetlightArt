// The moon of the normal look. Needs city_moon_face.wgsl; goes before city_plain.wgsl.
// Packed by gpu/night_sky.pack_moon.

// Members must match gpu/night_sky.MOON_BLOCK (tests/test_uniform_block.py checks).
struct Moon {
    disc: vec4<f32>,   // xyz = unit direction to its center, w = angular radius (rad)
    face: vec4<f32>,   // rgb = linear light of its lit side
    glow: vec4<f32>,   // rgb = linear light of the glow at its edge
    shape: vec4<f32>,  // x = phase (rad): 0 new, pi full, y = how strongly its surface shows
};

@group(1) @binding(0) var<uniform> moon: Moon;

const HAS_MOON: bool = true;
// Light of its dark side, over that of its lit side.
const EARTHSHINE: f32 = 0.004;
// The glow is two: one close to the disc, and a fainter one far around it (rad).
const NEAR_GLOW: f32 = 0.012;
const FAR_GLOW: f32 = 0.12;
const FAR_SHARE: f32 = 0.12;

// The light the moon adds to the sky in a direction. ``edge`` is half the width of
// the disc's soft edge (rad).
fn moon_sky(dir: vec3<f32>, edge: f32) -> vec3<f32> {
    let radius = moon.disc.w;
    // From the distance between the two: acos is too coarse for a small moon.
    let angle = 2.0 * asin(min(0.5 * length(dir - moon.disc.xyz), 1.0));
    let past = max(angle - radius, 0.0);
    let glow = (1.0 - FAR_SHARE) * exp(-past / (NEAR_GLOW + 0.3 * radius))
        + FAR_SHARE * exp(-past / (FAR_GLOW + radius));
    var light = moon.glow.rgb * glow;
    let cover = 1.0 - smoothstep(radius - edge, radius + edge, angle);
    if (cover > 0.0) {
        let place = disc_place(dir, angle, moon.disc);
        light += cover * moon.face.rgb * moon_surface(place, edge / radius, moon.shape.y)
            * mix(EARTHSHINE, 1.0, moon_light(place, moon.shape.x));
    }
    return light;
}
