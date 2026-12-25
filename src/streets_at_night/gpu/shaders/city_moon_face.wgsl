// A moon's face: where it is lit, and its seas. For every look with a moon; goes
// before city_neon.wgsl or city_night_moon.wgsl.

// Brightness of the moon's near side; the disc fills it. White without a picture.
@group(1) @binding(1) var moon_map: texture_2d<f32>;
@group(1) @binding(2) var moon_sampler: sampler;

// Width of the moon's soft edge between light and dark, as a cosine.
const TERMINATOR: f32 = 0.2;

// Where a view direction meets a disc in the sky: x right and y up, 1 at its edge.
// ``disc`` is the direction of its center and its radius (rad), ``angle`` between the two.
fn disc_place(dir: vec3<f32>, angle: f32, disc: vec4<f32>) -> vec2<f32> {
    let center = disc.xyz;
    let right = normalize(vec3<f32>(center.y + 1e-6, -center.x, 0.0));
    let across = dir - center * dot(dir, center);
    return vec2<f32>(dot(across, right), dot(across, cross(right, center)))
        * angle / disc.w / max(sin(angle), 1e-6);
}

// How brightly the sun lights the moon, a ball, at a place on its disc: 0 to 1.
// The light comes round from behind the moon by its right side to the viewer's.
// ``phase`` (rad) is 0 when new and pi when full.
fn moon_light(place: vec2<f32>, phase: f32) -> f32 {
    let toward_viewer = sqrt(max(1.0 - dot(place, place), 0.0));
    return smoothstep(0.0, TERMINATOR, place.x * sin(phase) - toward_viewer * cos(phase));
}

// How bright the moon's surface is at a place on its disc: its seas are darker.
// ``pixel`` is a pixel's width on the disc, in radii; ``strength`` that of the seas.
fn moon_surface(place: vec2<f32>, pixel: f32, strength: f32) -> f32 {
    let level = log2(max(0.5 * pixel * f32(textureDimensions(moon_map).x), 1.0));
    let uv = 0.5 + 0.5 * vec2<f32>(place.x, -place.y);
    return mix(1.0, textureSampleLevel(moon_map, moon_sampler, uv, level).r, strength);
}
