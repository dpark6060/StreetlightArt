// Ripples on water, shared by everything that draws a reflection. Needs
// city_common.wgsl.
//
// Water is flat; ripples only turn the direction it faces. The tile holds slopes and
// their squares, so where ripples are smaller than a pixel, their slopes average out
// but the squares tell how much they differ. That spread smears the reflection, and a
// small window shows the same light as a large export.

// Members must match gpu/water_frame.WATER_BLOCK (tests/test_uniform_block.py checks).
struct Water {
    waves: vec4<f32>,  // x = tiles per meter, y = the same for the second, smaller tile,
                       // z = slope of each tile, w = strength of calm and rough patches
    wind: vec4<f32>,   // xy = unit direction the ripples run, z = patches per meter,
                       // w = rays a pixel of water sends to buildings
    gains: vec4<f32>,  // x = reflection, y = buildings in it, z = lamps in it,
                       // w = pixels along a side of one texel of the smaller textures
    drift: vec4<f32>,  // x = tiles the calm and rough patches have moved with the wind
};

@group(3) @binding(0) var<uniform> water: Water;
@group(3) @binding(1) var wave_tile: texture_2d<f32>;
@group(3) @binding(2) var wave_sampler: sampler;

const PI: f32 = 3.14159265;

// Real water is never a perfect mirror, and a reflection sharper than this would
// flicker.
const LEAST_SPREAD: f32 = 0.0004;

// The second tile is turned, so the two never line up.
const TILE_TURN: mat2x2<f32> = mat2x2<f32>(0.8660254, 0.5, -0.5, 0.8660254);

struct Ripples {
    slope: vec2<f32>,  // of the water at a pixel, on average
    spread: f32,       // mean square of the slopes the pixel can't show
};

// One tile's slopes over a pixel, whose sides on the water are dx and dy (m).
fn read_tile(place: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>, tiles_per_m: f32) -> vec3<f32> {
    return textureSampleGrad(
        wave_tile, wave_sampler, place * tiles_per_m, dx * tiles_per_m, dy * tiles_per_m).xyz;
}

// The pixel of the picture a texel of a smaller texture stands for.
fn get_texel_pixel(texel: vec2<i32>) -> vec2<i32> {
    let side = i32(water.gains.w);
    return min(texel * side + side / 2, vec2<i32>(frame.viewport.xy) - 1);
}

// The other way: a pixel's place among those texels, whole where one stands for it.
fn get_texel_place(pixel: vec2<f32>) -> vec2<f32> {
    let side = water.gains.w;
    return (floor(pixel) - floor(side / 2.0)) / side;
}

// How rough the patch of water at a pixel is, -1 to 1: the tile's still part, stretched.
fn read_gust(place: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> f32 {
    let per_m = water.wind.z;
    let at = place * per_m - vec2<f32>(water.drift.x, 0.0);
    let slope = textureSampleGrad(wave_tile, wave_sampler, at, dx * per_m, dy * per_m).w;
    return clamp(1.5 * slope, -1.0, 1.0);
}

// Ripples over a square of ``pixels`` by ``pixels`` in the picture.
fn read_ripples(world: vec3<f32>, pixels: f32) -> Ripples {
    let to_camera = frame.camera.xyz - world;
    let distance = length(to_camera);
    let ahead = normalize(to_camera.xy + vec2<f32>(1e-4, 0.0));
    let pixel_m = pixels * distance / frame.camera.w;
    let into_wind = mat2x2<f32>(water.wind.x, -water.wind.y, water.wind.y, water.wind.x);
    let place = into_wind * world.xy;
    let dx = into_wind * vec2<f32>(-ahead.y, ahead.x) * pixel_m;
    // A pixel covers more of the water the lower the view.
    let dy = into_wind * ahead * pixel_m / max(abs(to_camera.z) / distance, 0.01);

    let first = read_tile(place, dx, dy, water.waves.x);
    let second = read_tile(TILE_TURN * place, TILE_TURN * dx, TILE_TURN * dy, water.waves.y);
    let steepness = water.waves.z * (1.0 + water.waves.w * read_gust(place, dx, dy));

    let slope = first.xy + second.xy * TILE_TURN;  // turned back
    let lost = first.z - dot(first.xy, first.xy) + second.z - dot(second.xy, second.xy);
    return Ripples(
        slope * into_wind * steepness,
        max(lost, 0.0) * steepness * steepness + LEAST_SPREAD);
}

fn get_normal(slope: vec2<f32>) -> vec3<f32> {
    return normalize(vec3<f32>(-slope, 1.0));
}

// Share of light water reflects, by the cosine of the angle to its normal.
fn get_fresnel(cos_angle: f32) -> f32 {
    let c = clamp(cos_angle, 0.0, 1.0);
    let g = sqrt(1.333 * 1.333 - 1.0 + c * c);
    let a = (g - c) / (g + c);
    let b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
    return 0.5 * a * a * (1.0 + b * b);
}

// One of ``count`` slopes, spread as the ripples a pixel can't show are.
fn pick_slope(ripples: Ripples, index: u32, count: f32) -> vec2<f32> {
    let radius = sqrt(-ripples.spread * log(1.0 - (f32(index) + 0.5) / count));
    let angle = 2.0 * PI * (f32(reverseBits(index)) / 4294967296.0);
    return ripples.slope + radius * vec2<f32>(cos(angle), sin(angle));
}

// Direction water with a slope reflects, seen along -to_camera. Water behind a
// ripple's crest can't be seen, so none of it reflects from below.
fn reflect_up(to_camera: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let dir = reflect(-to_camera, normal);
    return normalize(vec3<f32>(dir.xy, max(abs(dir.z), 0.002)));
}
