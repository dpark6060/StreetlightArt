// Neon composite: replaces fs_composite while a View > Vibe look is on. Needs
// city_common.wgsl, pool_falloff.wgsl and city_post.wgsl. Settings are
// config/vibe_schema.py, packed by gpu/vibes.py. Colors are sRGB.

struct Neon {
    sun: vec4<f32>,    // xyz = unit direction to the sun's center, w = angular radius (rad)
    lights: vec4<f32>, // x = filter strength, y = gain, z = warm/cool split, w = star gain
    haze: vec4<f32>,   // x = most it covers, y = distance (m), z = sky gradient's end (rad), w = sun glow
    image: vec4<f32>,  // x = hue shift (rad), y = saturation, z = contrast, w = brightness
    extra: vec4<f32>,  // x = sun opacity, y = share of windows in neon, z = their brightness
    colors: array<vec4<f32>, 24>,
};

@group(1) @binding(0) var<uniform> neon: Neon;

// Places in neon.colors.
const SHADOW: u32 = 0u;
const WARM: u32 = 1u;     // 4: dim to hottest
const COOL: u32 = 5u;     // 4: dim to hottest
const WALLS: u32 = 9u;
const ROOFS: u32 = 10u;
const SKY: u32 = 11u;     // 3: horizon to top
const SUN: u32 = 14u;     // 3: top to bottom
const SUN_GLOW: u32 = 17u;
const HAZE_NEAR: u32 = 18u;
const HAZE_FAR: u32 = 19u;
const WINDOWS: u32 = 20u;  // 4, picked at random

// Neighboring windows share a neon color: meters along the ground, and up.
const SIGN_SIZE: vec3<f32> = vec3<f32>(9.0, 9.0, 3.5);
// From this far on (m), signs double in size with every doubling of distance,
// so they don't turn into flickering single pixels.
const SIGN_FAR: f32 = 1500.0;

// Half the width of the blend between warm and cool lights.
const SPLIT_BLEND: f32 = 0.14;

// Blend through evenly spaced colors, t from 0 to 1.
fn ramp5(t: f32, colors: array<vec3<f32>, 5>) -> vec3<f32> {
    var stops = colors;
    let x = clamp(t, 0.0, 1.0) * 4.0;
    let i = min(u32(x), 3u);
    return mix(stops[i], stops[i + 1u], x - f32(i));
}

// Blend through three of the settings' colors, t from 0 to 1.
fn ramp3(t: f32, first: u32) -> vec3<f32> {
    let x = clamp(t, 0.0, 1.0) * 2.0;
    let i = first + min(u32(x), 1u);
    return mix(neon.colors[i].rgb, neon.colors[i + 1u].rgb, x - f32(i - first));
}

// From the shadow color up one of the light ramps.
fn light_ramp(level: f32, first: u32) -> vec3<f32> {
    return ramp5(level, array<vec3<f32>, 5>(
        neon.colors[SHADOW].rgb, neon.colors[first].rgb, neon.colors[first + 1u].rgb,
        neon.colors[first + 2u].rgb, neon.colors[first + 3u].rgb));
}

// The city's own brightness picks the color; its warmth picks between a pink
// ramp (sodium lamps, taillights) and a cyan one (white and blue lamps).
fn neon_city(graded: vec3<f32>) -> vec3<f32> {
    let level = neon.lights.y * dot(linear_to_srgb(graded), vec3<f32>(0.35, 0.45, 0.2));
    let warmth = (graded.r - graded.b) / max(graded.r + graded.b, 1e-5);
    let split = neon.lights.z;
    return mix(light_ramp(level, COOL), light_ramp(level, WARM),
               smoothstep(split - SPLIT_BLEND, split + SPLIT_BLEND, warmth));
}

fn neon_sky(elevation: f32) -> vec3<f32> {
    return ramp3(elevation / neon.haze.z, SKY);
}

// The sun's color by height on its disc: -1 at the bottom edge, 1 at the top.
fn neon_sun(height: f32) -> vec3<f32> {
    return ramp3(0.5 - 0.5 * height, SUN);
}

fn neon_backdrop(dir: vec3<f32>, stars: vec3<f32>) -> vec3<f32> {
    let radius = neon.sun.w;
    let angle = acos(clamp(dot(dir, neon.sun.xyz), -1.0, 1.0));
    let elevation = asin(clamp(dir.z, -1.0, 1.0));
    let edge = 1.0 / frame.camera.w;  // one pixel, in radians
    let disc = 1.0 - smoothstep(radius - edge, radius + edge, angle);
    let glow = exp(-max(angle - radius, 0.0) / (0.22 * radius));
    var sky = neon_sky(elevation) + linear_to_srgb(stars * neon.lights.w);
    sky = mix(sky, neon.colors[SUN_GLOW].rgb, neon.haze.w * neon.extra.x * glow);
    let height = (elevation - asin(neon.sun.z)) / radius;
    return mix(sky, neon_sun(height), disc * neon.extra.x);
}

// Buildings stand out from the ground: walls more than roofs. By albedo alpha,
// which is 0 for both while they catch no light (reflectance 0), and for walls
// at least WALL_SURFACE - pi.
fn neon_building(surface: f32) -> vec3<f32> {
    if (surface > WALL_SURFACE - 3.5 || surface == 0.0) {
        return neon.colors[WALLS].rgb;
    }
    return select(vec3<f32>(0.0), neon.colors[ROOFS].rgb, surface >= ROOF_SURFACE);
}

// A window's neon color (rgb), and 1 in w when it has one.
fn neon_window(world: vec3<f32>, distance: f32) -> vec4<f32> {
    let grow = exp2(max(floor(log2(distance / SIGN_FAR)) + 1.0, 0.0));
    // Turned off the compass axes, which many walls lie along.
    let turned = vec3<f32>(0.8 * world.x + 0.6 * world.y, 0.8 * world.y - 0.6 * world.x, world.z);
    let cell = vec3<u32>(vec3<i32>(floor(turned / (SIGN_SIZE * grow))));
    var h = cell.x * 1664525u + cell.y * 22695477u + cell.z * 1103515245u;
    h = (h ^ (h >> 16u)) * 2246822519u;
    h = (h ^ (h >> 13u)) * 3266489917u;
    h = h ^ (h >> 16u);
    let pick = f32(h & 0xffffu) / 65536.0;
    return vec4<f32>(neon.colors[WINDOWS + ((h >> 16u) & 3u)].rgb, f32(pick < neon.extra.y));
}

// Hue turns around the gray axis; then saturation, contrast and brightness.
fn adjust(color: vec3<f32>) -> vec3<f32> {
    let axis = vec3<f32>(0.57735027);
    let c = cos(neon.image.x);
    let turned = color * c + cross(axis, color) * sin(neon.image.x)
        + axis * dot(axis, color) * (1.0 - c);
    let gray = vec3<f32>(dot(turned, vec3<f32>(0.2126, 0.7152, 0.0722)));
    let saturated = mix(gray, turned, neon.image.y);
    return ((saturated - 0.5) * neon.image.z + 0.5) * neon.image.w;
}

// Breaks up the bands 8 bits leave in the sky's slow gradients.
fn dither(pixel: vec2<f32>) -> f32 {
    return (fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715)))) - 0.5) / 255.0;
}

@fragment
fn fs_neon(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(frag.xy);
    let depth = textureLoad(depth_tex, pixel, 0);
    let lights = textureLoad(lights_tex, pixel, 0).rgb * frame.grade.x;
    let to_surface = world_from_depth(frag.xy, depth) - frame.camera.xyz;
    var color: vec3<f32>;
    if (depth <= SKY_DEPTH) {
        color = neon_backdrop(normalize(to_surface), lights);
    } else {
        let albedo = textureLoad(albedo_tex, pixel, 0);
        let windows = textureLoad(windows_tex, pixel, 0).rgb;
        let linear = lights + frame.grade.x * (albedo.rgb
            + soft_knee(textureLoad(pools_tex, pixel, 0).rgb, frame.knee.x, frame.knee.y)
            + windows);
        var graded = clamp(linear, vec3<f32>(0.0), vec3<f32>(1.0));
        if (frame.grade2.x > 0.5) {
            graded = tonemap_aces(linear);
        }
        var filtered = max(neon_city(graded), neon_building(albedo.a));
        if (neon.extra.y > 0.0) {
            let sign = neon_window(frame.camera.xyz + to_surface, length(to_surface));
            let lit = linear_to_srgb(clamp(frame.grade.x * windows, vec3<f32>(0.0), vec3<f32>(1.0)));
            let level = max(lit.r, max(lit.g, lit.b));
            filtered = mix(filtered, sign.rgb * min(neon.extra.z * level, 1.0),
                           sign.w * smoothstep(0.05, 0.3, level));
        }
        color = mix(linear_to_srgb(graded), filtered, neon.lights.x);
        // Haze fills in the dark and leaves the lights shining through it.
        let level = max(color.r, max(color.g, color.b));
        let distance = length(to_surface);
        let haze = neon.haze.x * (1.0 - exp(-distance / neon.haze.y));
        let far = smoothstep(25000.0, 60000.0, distance);
        let haze_color = mix(neon.colors[HAZE_NEAR].rgb, neon.colors[HAZE_FAR].rgb, far);
        color = mix(color, haze_color, haze * (1.0 - 0.8 * smoothstep(0.3, 0.9, level)));
    }
    color = clamp(adjust(color) * vignette(floor(frag.xy)) + dither(frag.xy), vec3<f32>(0.0), vec3<f32>(1.0));
    if (frame.grade.w <= 0.5) {
        color = srgb_to_linear(color);  // the output format encodes it again
    }
    return vec4<f32>(color, 1.0);
}
