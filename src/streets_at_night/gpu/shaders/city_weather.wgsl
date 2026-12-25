// Weather in the composite, the same for every look: wet and white ground, the
// light of a flash, and the veil of haze, clouds, rain and snow in front of it all.
// Plugs into city_composite.wgsl, after a look file and with city_cloud_layer.wgsl, in
// place of city_clear.wgsl. Uniforms are packed by gpu/weather_frame.py.
//
// Under a look, the veil's light takes the look's colors through its look_veil();
// over it, the veil keeps its own.

// Members must match gpu/weather_frame.WEATHER_BLOCK (tests/test_uniform_block.py checks).
struct Weather {
    layer: vec4<f32>,       // x = 1 over the look, y = share of lamps' light that clouds cover,
                            // z = height the haze reaches up to (m)
    haze: vec4<f32>,        // rgb = linear light of rain and snow too far to see one by one,
                            // w = extinction (1/m)
    wet: vec4<f32>,         // x = wetness
    snow: vec4<f32>,        // rgb = linear light of unlit snow, w = cover
    flash: vec4<f32>,       // xyz = where lightning flashes (m), w = distance it halves over (m)
    flash_light: vec4<f32>, // rgb = its light on the city
};

@group(2) @binding(0) var<uniform> weather: Weather;
@group(2) @binding(1) var clouds_tex: texture_2d<f32>;  // rgb = light, a = how much they cover
@group(2) @binding(2) var fall_tex: texture_2d<f32>;    // the same for drops and flakes
// The cloud layer itself, as in city_clouds.wgsl; all 0 without clouds.
@group(2) @binding(3) var<uniform> clouds: Clouds;
@group(2) @binding(4) var noise_tex: texture_2d<f32>;
@group(2) @binding(5) var noise_sampler: sampler;
@group(2) @binding(6) var glow_tex: texture_2d<f32>;
@group(2) @binding(7) var glow_sampler: sampler;

// Lamps and signs that wet ground mirrors stand about this high (m).
const MIRRORED_HEIGHT: f32 = 14.0;
const MIRROR_TAPS: i32 = 12;
// Water's reflection looking straight down on it.
const WATER_F0: f32 = 0.02;
// How much brighter snow is under a lamp than bare ground.
const SNOW_GAIN: f32 = 1.6;
// Surfaces under a flash are this bright, on top of their own color.
const FLASH_FLOOR: f32 = 0.03;

fn hash21(cell: vec2<f32>) -> f32 {
    let p = vec2<u32>(vec2<i32>(cell));
    var h = p.x * 1664525u + p.y * 22695477u;
    h = (h ^ (h >> 16u)) * 2246822519u;
    h = (h ^ (h >> 13u)) * 3266489917u;
    return f32((h ^ (h >> 16u)) & 0xffffu) / 65535.0;
}

// Smooth noise, 0 to 1, about ``size`` meters from one blob to the next. It
// evens out where a blob gets smaller than a few pixels.
fn patches(xy: vec2<f32>, size: f32, pixel_m: f32) -> f32 {
    let p = xy / size;
    let cell = floor(p);
    let f = smoothstep(vec2<f32>(0.0), vec2<f32>(1.0), p - cell);
    let value = mix(
        mix(hash21(cell), hash21(cell + vec2<f32>(1.0, 0.0)), f.x),
        mix(hash21(cell + vec2<f32>(0.0, 1.0)), hash21(cell + vec2<f32>(1.0, 1.0)), f.x), f.y);
    return mix(value, 0.5, smoothstep(0.15, 0.5, pixel_m / size));
}

// Light of lamps and windows mirrored in wet ground: what stands above a pixel
// on screen, smeared down over it.
fn mirrored_light(pixel: vec2<f32>, distance: f32, steepness: f32) -> vec3<f32> {
    let level = sqrt(max(1.0 - steepness * steepness, 0.0));
    let reach = min(2.0 * MIRRORED_HEIGHT * level * frame.camera.w / distance, 0.4 * frame.viewport.y);
    let start = fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
    var sum = vec3<f32>(0.0);
    for (var i = 0; i < MIRROR_TAPS; i = i + 1) {
        let share = (f32(i) + start) / f32(MIRROR_TAPS);
        let tap = vec2<i32>(vec2<f32>(pixel.x, pixel.y - 1.0 - reach * share));
        if (tap.y < 0) {
            break;
        }
        // Capped, so a lamp's core gives a streak and not a row of dots.
        sum += (1.0 - share)
            * min(textureLoad(lights_tex, tap, 0).rgb + textureLoad(windows_tex, tap, 0).rgb, vec3<f32>(1.5));
    }
    return sum * 2.0 / f32(MIRROR_TAPS);
}

// How squarely a surface faces a direction: roofs and ground up, walls by their angle.
fn surface_facing(kind: f32, dir: vec3<f32>) -> f32 {
    if (is_wall(kind)) {
        let angle = kind - WALL_SURFACE;
        return max(dot(vec2<f32>(cos(angle), sin(angle)), dir.xy), 0.0);
    }
    return max(dir.z, 0.0);
}

fn weather_surface(surface: Surface, albedo: vec3<f32>, pools: vec3<f32>) -> vec3<f32> {
    if (surface.depth <= SKY_DEPTH) {
        return albedo + pools;
    }
    let world = world_from_depth(surface.pixel, surface.depth);
    let to_camera = frame.camera.xyz - world;
    let distance = length(to_camera);
    let steepness = clamp(to_camera.z / distance, 0.0, 1.0);
    let pixel_m = distance / frame.camera.w / max(steepness, 0.05);
    let is_ground = surface.kind >= 0.5 && surface.kind < ROOF_SURFACE - 0.5;
    var unlit = albedo;
    var lit = pools;
    if (is_ground && weather.wet.x > 0.0) {
        let puddle = smoothstep(0.35, 0.75, patches(world.xy, 7.0, pixel_m));
        let wet = weather.wet.x;
        let glance = pow(1.0 - steepness, 5.0);
        let mirror = (WATER_F0 + (1.0 - WATER_F0) * glance) * wet * mix(0.6, 1.4, puddle);
        unlit *= 1.0 - 0.45 * wet;
        lit = lit * (1.0 - 0.3 * wet) + mirror * mirrored_light(surface.pixel, distance, steepness);
    }
    if (weather.snow.w > 0.0 && (is_ground || surface.kind == ROOF_SURFACE)) {
        let patch_size = 0.65 * patches(world.xy, 23.0, pixel_m) + 0.35 * patches(world.yx, 5.0, pixel_m);
        let cover = smoothstep(1.0 - 1.25 * weather.snow.w, 1.25 - 1.25 * weather.snow.w, patch_size);
        unlit = mix(unlit, weather.snow.rgb, cover);
        lit *= 1.0 + SNOW_GAIN * cover;
    }
    let to_flash = weather.flash.xyz - world;
    let apart = length(to_flash);
    let near = weather.flash.w * weather.flash.w / (apart * apart + weather.flash.w * weather.flash.w);
    let flash = weather.flash_light.rgb * near * (0.25 + 0.75 * surface_facing(surface.kind, to_flash / apart));
    return unlit + lit + (unlit * 8.0 + FLASH_FLOOR) * flash;
}

// Lay something with its own light and cover over what is behind it.
fn lay(front: vec4<f32>, behind: vec4<f32>) -> vec4<f32> {
    return front + behind * (1.0 - front.a);
}

fn brightest(color: vec3<f32>) -> f32 {
    return max(color.r, max(color.g, color.b));
}

// How far a view ray runs through air with rain or snow in it.
fn haze_distance(surface: Surface) -> f32 {
    let to_surface = world_from_depth(surface.pixel, surface.depth) - frame.camera.xyz;
    let distance = length(to_surface);
    let rise = to_surface.z / distance;
    let headroom = max(weather.layer.z - frame.camera.z, 0.0);
    if (headroom <= 0.0) {
        // From above, only the way below the top counts.
        let way = (weather.layer.z - frame.camera.z) / min(rise, -1e-4);
        return max(distance - way, 0.0);
    }
    return select(distance, min(distance, headroom / max(rise, 1e-4)), rise > 0.0);
}

// The finished color with everything in the air laid over it. ``seen`` is the light
// it was made from.
fn weather_veil(surface: Surface, seen: vec3<f32>, color: vec3<f32>) -> vec3<f32> {
    let pixel = vec2<i32>(surface.pixel);
    let cloud = textureLoad(clouds_tex, pixel, 0);
    let fall = textureLoad(fall_tex, pixel, 0);
    let haze = 1.0 - exp(-weather.haze.w * haze_distance(surface));
    let veil = lay(fall, lay(cloud, vec4<f32>(weather.haze.rgb * haze, haze)));

    // Lamps shine through what is behind them; the light table already dims them by
    // the haze. A look's tone curve then leaves bright ones brighter than their share.
    let through = 1.0 - veil.a;
    let lamps = min(surface.lights, seen);
    let passed = (seen - lamps) * through + lamps * (1.0 - fall.a) * (1.0 - cloud.a * weather.layer.y);
    let before = brightest(tonemap(seen * frame.grade.x));
    let after = brightest(tonemap(passed * frame.grade.x));
    let lamp_share = clamp(4.0 * brightest(tonemap(lamps * frame.grade.x)), 0.0, 1.0);
    let share = mix(through, after / max(before, 1e-5), lamp_share);

    var veil_color = tonemap(veil.rgb / max(veil.a, 1e-4) * frame.grade.x);
    if (weather.layer.x < 0.5) {
        veil_color = look_veil(veil_color) * vignette(surface.pixel);
    }
    return color * share + veil_color * veil.a;
}

// The clouds and hazy air in front of the sky in a direction, seen from a place on the
// water: their finished color, and in a how much they cover.
fn weather_sky(water_at: vec3<f32>, dir: vec3<f32>, blur: f32) -> vec4<f32> {
    let headroom = max(weather.layer.z - water_at.z, 0.0);
    let haze = 1.0 - exp(-weather.haze.w * headroom / max(dir.z, 1e-3));
    let veil = lay(vec4<f32>(weather.haze.rgb * haze, haze), clouds_above(water_at, dir, blur));
    if (veil.a <= 0.0) {
        return vec4<f32>(0.0);
    }
    var veil_color = tonemap(veil.rgb / veil.a * frame.grade.x);
    if (weather.layer.x < 0.5) {
        veil_color = look_veil(veil_color);
    }
    return vec4<f32>(veil_color, veil.a);
}
