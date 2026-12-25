// The look of every vibe (View > Vibe): the city's light turned into the vibe's
// colors, under its own sky and haze. Plugs into city_composite.wgsl. Settings are
// config/vibe_schema.py, packed by gpu/vibe_uniforms.py. Colors are sRGB.

// Members must match gpu/vibe_uniforms.VIBE_BLOCK (tests/test_uniform_block.py checks).
struct Neon {
    disc: vec4<f32>,   // the sun or moon: xyz = unit direction to its center, w = angular radius (rad)
    lights: vec4<f32>, // x = filter strength, y = gain, z = warm/cool split
    haze: vec4<f32>,   // x = most it covers, y = distance (m), z = sky gradient's end (rad), w = disc glow
    image: vec4<f32>,  // x = hue shift (rad), y = saturation, z = contrast, w = brightness
    extra: vec4<f32>,  // x = disc opacity, y = share of windows in neon, z = their brightness,
                       // w = how much the haze and the disc affect each other
    moon: vec4<f32>,   // x = 1 when the disc is the moon, y = phase (rad): 0 new, pi full,
                       // z = how strongly its surface shows
    shadow: vec4<f32>,
    warm: array<vec4<f32>, 4>,         // dim to hottest
    cool: array<vec4<f32>, 4>,         // dim to hottest
    walls: vec4<f32>,
    roofs: vec4<f32>,
    outline: vec4<f32>,
    sky: array<vec4<f32>, 3>,          // horizon to top
    disc_face: array<vec4<f32>, 3>,    // top to bottom
    disc_glow: vec4<f32>,
    haze_near: vec4<f32>,
    haze_far: vec4<f32>,
    window_colors: array<vec4<f32>, 4>,  // picked at random
};

@group(1) @binding(0) var<uniform> neon: Neon;
// Brightness of the moon's near side; the disc fills it. White without a picture.
@group(1) @binding(1) var moon_map: texture_2d<f32>;
@group(1) @binding(2) var moon_sampler: sampler;

// Neighboring windows share a neon color: meters along the ground, and up.
const SIGN_SIZE: vec3<f32> = vec3<f32>(9.0, 9.0, 3.5);
// From this far on (m), signs double in size with every doubling of distance,
// so they don't turn into flickering single pixels.
const SIGN_FAR: f32 = 1500.0;

// How much of the moon's tint its dark side shows over the sky.
const EARTHSHINE: f32 = 0.07;
// Width of the moon's soft edge between light and dark, as a cosine.
const TERMINATOR: f32 = 0.2;

// Haze turns to its far color this many times slower than it builds up. By 60 km
// it always has: that is where it meets the sky.
const HAZE_FAR_REACH: f32 = 3.0;

// Up the sky, haze thins to a third over this angle (rad).
const HAZE_HEIGHT: f32 = 0.1;
// The disc's light in the haze fades to a third over this angle from its edge (rad).
const HAZE_GLOW_WIDTH: f32 = 0.35;

// How much lighter a wall facing the sun or moon is, and how much darker one
// turned away, at full side shading.
const SIDE_CONTRAST: f32 = 0.7;

// Half the width of the blend between warm and cool lights.
const SPLIT_BLEND: f32 = 0.14;

// Blend through evenly spaced colors, t from 0 to 1.
fn ramp5(t: f32, colors: array<vec3<f32>, 5>) -> vec3<f32> {
    var stops = colors;
    let x = clamp(t, 0.0, 1.0) * 4.0;
    let i = min(u32(x), 3u);
    return mix(stops[i], stops[i + 1u], x - f32(i));
}

fn ramp3(t: f32, colors: array<vec4<f32>, 3>) -> vec3<f32> {
    var stops = colors;
    let x = clamp(t, 0.0, 1.0) * 2.0;
    let i = min(u32(x), 1u);
    return mix(stops[i].rgb, stops[i + 1u].rgb, x - f32(i));
}

// From the shadow color up one of the light ramps.
fn light_ramp(level: f32, colors: array<vec4<f32>, 4>) -> vec3<f32> {
    return ramp5(level, array<vec3<f32>, 5>(
        neon.shadow.rgb, colors[0].rgb, colors[1].rgb, colors[2].rgb, colors[3].rgb));
}

// The city's own brightness picks the color; its warmth picks between a pink
// ramp (sodium lamps, taillights) and a cyan one (white and blue lamps).
fn neon_city(mapped: vec3<f32>) -> vec3<f32> {
    let level = neon.lights.y * dot(linear_to_srgb(mapped), vec3<f32>(0.35, 0.45, 0.2));
    let warmth = (mapped.r - mapped.b) / max(mapped.r + mapped.b, 1e-5);
    let split = neon.lights.z;
    return mix(light_ramp(level, neon.cool), light_ramp(level, neon.warm),
               smoothstep(split - SPLIT_BLEND, split + SPLIT_BLEND, warmth));
}

fn neon_sky(elevation: f32) -> vec3<f32> {
    return ramp3(elevation / neon.haze.z, neon.sky);
}

// The disc's color by height on it: -1 at the bottom edge, 1 at the top.
fn neon_disc(height: f32) -> vec3<f32> {
    return ramp3(0.5 - 0.5 * height, neon.disc_face);
}

// Where a view direction meets the disc: x right and y up, 1 at its edge.
// ``angle`` is between the direction and the disc's center.
fn disc_place(dir: vec3<f32>, angle: f32) -> vec2<f32> {
    let center = neon.disc.xyz;
    let right = normalize(vec3<f32>(center.y + 1e-6, -center.x, 0.0));
    let across = dir - center * dot(dir, center);
    return vec2<f32>(dot(across, right), dot(across, cross(right, center)))
        * angle / neon.disc.w / max(sin(angle), 1e-6);
}

// How brightly the sun lights the moon, a ball, at a place on its disc: 0 to 1.
// The light comes round from behind the moon by its right side to the viewer's.
fn moon_light(place: vec2<f32>) -> f32 {
    let toward_viewer = sqrt(max(1.0 - dot(place, place), 0.0));
    let phase = neon.moon.y;
    return smoothstep(0.0, TERMINATOR, place.x * sin(phase) - toward_viewer * cos(phase));
}

// How bright the moon's surface is at a place on its disc: its seas are darker.
// ``pixel`` is a pixel's width on the disc, in radii.
fn moon_surface(place: vec2<f32>, pixel: f32) -> f32 {
    let level = log2(max(0.5 * pixel * f32(textureDimensions(moon_map).x), 1.0));
    let uv = 0.5 + 0.5 * vec2<f32>(place.x, -place.y);
    return mix(1.0, textureSampleLevel(moon_map, moon_sampler, uv, level).r, neon.moon.z);
}

// How much of the disc's glow color the haze takes on, at an angle from its center.
fn haze_glow(angle: f32) -> f32 {
    return neon.extra.w * neon.haze.w * neon.extra.x
        * exp(-max(angle - neon.disc.w, 0.0) / HAZE_GLOW_WIDTH);
}

fn disc_angle(dir: vec3<f32>) -> f32 {
    return acos(clamp(dot(dir, neon.disc.xyz), -1.0, 1.0));
}

// How much of the horizon's color its glowing band brings to a pixel.
fn horizon_share(pixel: vec2<f32>) -> f32 {
    return min(frame.atmos.w * horizon_fade(pixel), 1.0);
}

// The sky with its disc. ``lights`` is what shines in front of it: glows and stars
// (sRGB). ``edge`` is half the width of the disc's soft edge (rad).
fn neon_backdrop(dir: vec3<f32>, pixel: vec2<f32>, lights: vec3<f32>, edge: f32) -> vec3<f32> {
    let radius = neon.disc.w;
    let angle = disc_angle(dir);
    let elevation = asin(clamp(dir.z, -1.0, 1.0));
    let disc = 1.0 - smoothstep(radius - edge, radius + edge, angle);
    let glow = exp(-max(angle - radius, 0.0) / (0.22 * radius));
    let glow_color = neon.disc_glow.rgb;
    let glow_share = neon.haze.w * neon.extra.x * glow;
    let haze = exp(-max(elevation, 0.0) / HAZE_HEIGHT);
    let haze_share = haze * haze_glow(angle);
    let clear = mix(neon_sky(elevation), neon.sky[0].rgb, horizon_share(pixel));
    var sky = clear + lights;
    sky = mix(mix(sky, glow_color, glow_share), glow_color, haze_share);
    let height = (elevation - asin(neon.disc.z)) / radius;
    var face = neon_disc(height);
    if (neon.moon.x > 0.5) {
        // The dark side is the sky, but hides the stars behind it.
        let dark = mix(mix(clear, glow_color, glow_share), glow_color, haze_share);
        let place = disc_place(dir, angle);
        face = mix(dark, face * moon_surface(place, edge / radius),
                   mix(EARTHSHINE, 1.0, moon_light(place)));
    }
    return mix(sky, face, disc * neon.extra.x * (1.0 - neon.extra.w * haze));
}

// Buildings stand out from the ground: walls more than roofs.
fn neon_building(kind: f32) -> vec3<f32> {
    if (is_wall(kind)) {
        return neon.walls.rgb * (1.0 + SIDE_CONTRAST * frame.relief.z * wall_facing(kind));
    }
    return select(vec3<f32>(0.0), neon.roofs.rgb, kind >= ROOF_SURFACE);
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
    return vec4<f32>(neon.window_colors[(h >> 16u) & 3u].rgb, f32(pick < neon.extra.y));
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

// The haze in front of a surface: its color, and in w how much it covers.
fn neon_haze(to_surface: vec3<f32>, distance: f32) -> vec4<f32> {
    let far = max(1.0 - exp(-distance / (HAZE_FAR_REACH * neon.haze.y)),
                  smoothstep(25000.0, 60000.0, distance));
    let color = mix(mix(neon.haze_near.rgb, neon.haze_far.rgb, far),
                    neon.disc_glow.rgb, haze_glow(disc_angle(to_surface / distance)));
    return vec4<f32>(color, neon.haze.x * (1.0 - exp(-distance / neon.haze.y)));
}

// The city below the sky, in the vibe's colors.
fn neon_ground(surface: Surface, mapped: vec3<f32>, to_surface: vec3<f32>) -> vec3<f32> {
    let distance = length(to_surface);
    var filtered = max(neon_city(mapped), neon_building(surface.kind));
    if (neon.extra.y > 0.0) {
        let sign = neon_window(frame.camera.xyz + to_surface, distance);
        let lit = linear_to_srgb(frame.grade.x * surface.windows);
        let level = max(lit.r, max(lit.g, lit.b));
        filtered = mix(filtered, sign.rgb * min(neon.extra.z * level, 1.0),
                       sign.w * smoothstep(0.05, 0.3, level));
    }
    var color = mix(linear_to_srgb(mapped), filtered, neon.lights.x);
    color = mix(color, neon.outline.rgb, building_outline(surface));
    // Haze and the horizon's glow fill in the dark and leave the lights shining through.
    let level = max(color.r, max(color.g, color.b));
    let dark = 1.0 - 0.8 * smoothstep(0.3, 0.9, level);
    let haze = neon_haze(to_surface, distance);
    color = mix(color, haze.rgb, haze.a * dark);
    return mix(color, neon.sky[0].rgb, horizon_share(surface.pixel) * dark);
}

// The vibe paints its own sky, so only what shines in front of it counts there.
fn look_light(surface: Surface, light: vec3<f32>) -> vec3<f32> {
    return select(light, surface.lights, surface.depth <= SKY_DEPTH);
}

fn look_color(surface: Surface, mapped: vec3<f32>) -> vec3<f32> {
    let to_surface = world_from_depth(surface.pixel, surface.depth) - frame.camera.xyz;
    var color: vec3<f32>;
    if (surface.depth <= SKY_DEPTH) {
        let edge = 1.0 / frame.camera.w;  // one pixel, in radians
        color = neon_backdrop(normalize(to_surface), surface.pixel, linear_to_srgb(mapped), edge);
    } else {
        color = neon_ground(surface, mapped, to_surface);
    }
    color = clamp(adjust(color) + dither(surface.pixel), vec3<f32>(0.0), vec3<f32>(1.0));
    return srgb_to_linear(color) * vignette(surface.pixel);
}

fn look_sky(dir: vec3<f32>, blur: f32) -> vec3<f32> {
    // The row the direction is in, for the glow along the horizon.
    let rise = dir.z / max(length(dir.xy), 1e-3) * frame.camera.w;
    let pixel = vec2<f32>(0.0, frame.viewport.z - rise);
    let color = adjust(neon_backdrop(dir, pixel, vec3<f32>(0.0), max(blur, 1.0 / frame.camera.w)));
    return srgb_to_linear(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)));
}

// The sky's reflection is a picture, not a lamp: haze covers its bright parts too.
fn look_air(surface: Surface, sky: vec3<f32>) -> vec3<f32> {
    let to_surface = world_from_depth(surface.pixel, surface.depth) - frame.camera.xyz;
    let haze = neon_haze(to_surface, length(to_surface));
    let hazy = mix(linear_to_srgb(sky), adjust(haze.rgb), haze.a);
    let color = mix(hazy, adjust(neon.sky[0].rgb), horizon_share(surface.pixel));
    return srgb_to_linear(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)));
}

// Weather in the vibe's colors.
fn look_veil(mapped: vec3<f32>) -> vec3<f32> {
    let color = adjust(mix(linear_to_srgb(mapped), neon_city(mapped), neon.lights.x));
    return srgb_to_linear(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)));
}
