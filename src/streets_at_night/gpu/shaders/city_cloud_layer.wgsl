// The cloud layer: a slab whose thickness comes from two drifting noise tiles, and
// the light in it. Shared by the pass that draws the clouds (city_clouds.wgsl) and the
// composite, whose water reflects them (city_weather.wgsl). Needs city_common.wgsl, and
// a file that binds clouds, noise_tex, noise_sampler, glow_tex and glow_sampler.
//
// Light comes from straight below (the city) and straight above (the moon), so how much
// of it reaches a point follows from the thickness there: no second march toward a
// light. Uniforms are packed by gpu/clouds.py.

// Members must match gpu/clouds.CLOUD_BLOCK (tests/test_uniform_block.py checks).
struct Clouds {
    slab: vec4<f32>,         // x = underside (m), y = most thickness (m), z = extinction (1/m),
                             // w = distance they are gone at (m)
    shape: vec4<f32>,        // x = noise level clouds start at, y = softness, z = weight of the
                             // second tile, w = steps
    first_tile: vec4<f32>,   // xy = drift (tiles), z = tiles per meter
    second_tile: vec4<f32>,  // the same
    tint: vec4<f32>,         // rgb = share of light given back
    moonlight: vec4<f32>,    // rgb = linear light on their tops
    glow_box: vec4<f32>,     // xy = south-west corner of the glow map (m), z = maps per meter,
                             // w = strength
    far_glow: vec4<f32>,     // rgb = linear light from below, everywhere
    flash: vec4<f32>,        // xyz = where lightning flashes (m), w = its reach (m)
    flash_light: vec4<f32>,  // rgb = its linear light
};

// The second tile is turned by this angle, so the two never line up.
const TURN: vec2<f32> = vec2<f32>(0.8660254, 0.5);
// Light goes this much deeper into a cloud than sight does.
const LIGHT_DEPTH: f32 = 0.16;

fn read_noise(place: vec2<f32>, tile: vec4<f32>, footprint: f32) -> vec2<f32> {
    let level = log2(max(footprint * tile.z * f32(textureDimensions(noise_tex).x), 1.0));
    return textureSampleLevel(noise_tex, noise_sampler, place * tile.z - tile.xy, level).rg;
}

// Thickness of the clouds over a place (m), averaged over ``footprint`` meters.
// What averaging takes out of the noise comes back as softness, so distant
// clouds keep covering the same share of the sky.
fn cloud_thickness(xy: vec2<f32>, footprint: f32) -> f32 {
    let turned = vec2<f32>(TURN.x * xy.x - TURN.y * xy.y, TURN.y * xy.x + TURN.x * xy.y);
    let first = read_noise(xy, clouds.first_tile, footprint);
    let second = read_noise(turned, clouds.second_tile, footprint);
    let weight = clouds.shape.z;
    let whole = 1.0 + weight * weight;
    let noise = (first.x + weight * second.x) / sqrt(whole);
    let lost = max(first.y - first.x * first.x + weight * weight * (second.y - second.x * second.x), 0.0) / whole;
    let soft = sqrt(clouds.shape.y * clouds.shape.y + lost);
    let above = noise - clouds.shape.x;
    let fill = smoothstep(-soft, soft, above);
    return clouds.slab.y * fill * (0.55 + 0.45 * clamp(0.5 * above, 0.0, 1.0));
}

// Share of a cloud left at a distance along a ray: they fade out.
fn cloud_fade(at: f32) -> f32 {
    return 1.0 - smoothstep(0.35 * clouds.slab.w, clouds.slab.w, at);
}

// Light inside a cloud at a height over its underside, before its tint.
fn cloud_light(place: vec3<f32>, height: f32, thickness: f32, density: f32) -> vec3<f32> {
    let uv = (place.xy - clouds.glow_box.xy) * clouds.glow_box.z;
    let city = textureSampleLevel(glow_tex, glow_sampler, vec2<f32>(uv.x, uv.y), 0.0).rgb
        * clouds.glow_box.w + clouds.far_glow.rgb;
    let depth = LIGHT_DEPTH * density;
    var light = city * exp(-depth * height)
        + clouds.moonlight.rgb * exp(-depth * max(thickness - height, 0.0));
    let apart = place - clouds.flash.xyz;
    let reach = clouds.flash.w * clouds.flash.w;
    light += clouds.flash_light.rgb * reach / (dot(apart, apart) + reach);
    return light;
}

// The clouds a ray up from below them meets, as light and cover: one look at their
// thickness instead of steps, for reflections. ``blur`` is how wide the ray is (rad).
fn clouds_above(origin: vec3<f32>, dir: vec3<f32>, blur: f32) -> vec4<f32> {
    let slab = clouds.slab;
    // Halfway up the thicker clouds.
    let at = (slab.x + 0.35 * slab.y - origin.z) / max(dir.z, 1e-4);
    if (slab.y <= 0.0 || at <= 0.0 || at >= slab.w) {
        return vec4<f32>(0.0);
    }
    let place = origin + dir * at;
    // What the ray's width covers is longer the lower it is; between its two sides.
    let width = at * blur / sqrt(dir.z);
    let crossed = 0.5 * slab.y * length(dir.xy) / dir.z;
    let thickness = cloud_thickness(place.xy, max(width, crossed));
    // Gaps and distance thin the cover, not the cloud: at a low angle even a thin cloud
    // hides everything, which would give the reflection hard edges.
    let filled = min(thickness / (0.5 * slab.y), 1.0);
    let cover = filled * cloud_fade(at) * (1.0 - exp(-slab.z * 0.35 * slab.y / dir.z));
    let light = cloud_light(place, 0.35 * thickness, thickness, slab.z) * clouds.tint.rgb;
    return vec4<f32>(light * cover, cover);
}
