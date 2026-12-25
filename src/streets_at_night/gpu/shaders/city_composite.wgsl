// The last step of every frame, the same for every look: add up the light, expose
// it, tone map it, encode it. Needs city_common.wgsl and pool_falloff.wgsl
// (soft_knee), and three things after it: a look, city_plain.wgsl or city_neon.wgsl,
// behind the moon files it needs; the weather, city_clear.wgsl or city_weather.wgsl; and the water, city_dry.wgsl or
// city_water.wgsl.
//
// A look file defines the five places a look plugs in:
//   look_light(surface, light) -> what the scene's linear light becomes before
//       exposure and the tone map
//   look_color(surface, mapped) -> the finished linear color, 0 to 1, from the
//       tone mapped one
//   look_veil(mapped) -> the same for the light of haze, clouds, rain and snow, which
//       belongs to no surface
//   look_sky(dir, blur) -> the finished color of the sky in a direction, without stars,
//       blurred over about ``blur`` radians; water reflects it
//   look_air(surface, sky) -> that reflection as seen through the look's haze between
//       the water and the camera
//
// A water file defines two:
//   water_light(surface, light) -> the scene's light with the city's reflection in it
//   water_sky(surface, color) -> the finished color with the sky's reflection on it
//
// A weather file defines three:
//   weather_sky(water_at, dir, blur) -> what is in front of the sky in a direction, seen
//       from a place on the water: its finished color, and in a how much it covers
//   weather_surface(surface, albedo, pools) -> their sum, on wet, white or lit up ground
//   weather_veil(surface, seen, color) -> the finished color with what is in the air
//       laid over it; ``seen`` is the light it was made from
//
// An effect every look should have goes in this file, with its strength in
// [relief], [atmosphere] or another shared section, never in a vibe's settings.

@group(0) @binding(1) var albedo_tex: texture_2d<f32>;
@group(0) @binding(2) var pools_tex: texture_2d<f32>;
@group(0) @binding(3) var windows_tex: texture_2d<f32>;
@group(0) @binding(4) var lights_tex: texture_2d<f32>;
@group(0) @binding(5) var depth_tex: texture_depth_2d;

// What a look knows about a pixel.
struct Surface {
    pixel: vec2<f32>,    // its center in the frame
    depth: f32,          // reversed; SKY_DEPTH where there is only sky
    kind: f32,           // albedo alpha: see ROOF_SURFACE and WALL_SURFACE
    windows: vec3<f32>,  // linear light of windows here
    lights: vec3<f32>,   // linear light of lamps, their glows and stars here
};

@vertex
fn vs_composite(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(positions[vertex_index], 0.0, 1.0);
}

// Strength of the glowing band along the horizon at a pixel, over its peak: 0 to 1.
fn horizon_fade(pixel: vec2<f32>) -> f32 {
    let half_width = frame.atmos.z;
    let offset = abs(floor(pixel.y) - frame.viewport.z);
    if (half_width <= 0.0 || offset >= half_width) {
        return 0.0;
    }
    return (1.0 - offset / half_width) * (1.0 - offset / half_width);
}

// Multiplies linear light.
fn vignette(pixel: vec2<f32>) -> f32 {
    let center = frame.viewport.xy / 2.0;
    let half_diag = length(center);
    let inner = frame.grade.z * half_diag;
    let fade_range = max(half_diag - inner, 1.0);
    let t = clamp((length(floor(pixel) - center) - inner) / fade_range, 0.0, 1.0);
    return 1.0 - frame.grade.y * t;
}

// --- building relief: outlines and side shading --------------------------

// The line stays whole while its width covers this much of the city (m), and is
// gone at the second: farther buildings would turn into scribble.
const OUTLINE_FADE_M: vec2<f32> = vec2<f32>(2.0, 8.0);

fn is_wall(kind: f32) -> bool {
    return kind > WALL_SURFACE - 3.5;
}

// By albedo alpha, which is 0 for buildings while nothing needs their surface.
fn is_building(kind: f32) -> bool {
    return kind == 0.0 || kind >= ROOF_SURFACE;
}

// How sharply the surface bends away from the viewer at a pixel, along one axis:
// a difference in slope. Depth changes evenly across a flat surface, at any
// angle, so only edges count, and only on their near side.
fn depth_bend(pixel: vec2<i32>, step: vec2<i32>, depth: f32) -> f32 {
    let before = pixel - step;
    let after = pixel + step;
    if (any(before < vec2<i32>(0)) || any(after >= vec2<i32>(frame.viewport.xy))) {
        return 0.0;
    }
    let sides = textureLoad(depth_tex, before, 0) + textureLoad(depth_tex, after, 0);
    return (2.0 * depth - sides) / depth * frame.camera.w / frame.relief.y;
}

// Strength of the outline at a pixel, 0 to 1.
fn building_outline(surface: Surface) -> f32 {
    let depth = surface.depth;
    if (frame.relief.x <= 0.0 || depth <= SKY_DEPTH || !is_building(surface.kind)) {
        return 0.0;
    }
    let pixel = vec2<i32>(surface.pixel);
    let width = i32(frame.relief.y);
    let bend = max(depth_bend(pixel, vec2<i32>(width, 0), depth),
                   depth_bend(pixel, vec2<i32>(0, width), depth));
    let distance = length(world_from_depth(surface.pixel, depth) - frame.camera.xyz);
    let fade = 1.0 - smoothstep(OUTLINE_FADE_M.x, OUTLINE_FADE_M.y,
                                frame.relief.y * distance / frame.camera.w);
    // A corner of the building, then a gap to whatever is behind it.
    return frame.relief.x * fade * (0.4 * smoothstep(0.3, 1.0, bend) + 0.6 * smoothstep(4.0, 16.0, bend));
}

// How squarely a wall faces the light of the side shading: -1 to 1.
fn wall_facing(kind: f32) -> f32 {
    return cos(kind - WALL_SURFACE - frame.relief.w);
}

// --- the chain ------------------------------------------------------------

fn linear_to_srgb(linear: vec3<f32>) -> vec3<f32> {
    let lin = clamp(linear, vec3<f32>(0.0), vec3<f32>(1.0));
    let high = 1.055 * pow(lin, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(high, lin * 12.92, lin <= vec3<f32>(0.0031308));
}

// Added to sRGB, breaks up the bands 8 bits leave in the sky's slow gradients.
fn dither(pixel: vec2<f32>) -> f32 {
    return (fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715)))) - 0.5) / 255.0;
}

fn tonemap(x: vec3<f32>) -> vec3<f32> {
    if (frame.grade2.x > 0.5) {
        return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14),
                     vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return clamp(x, vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_composite(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(frag.xy);
    let albedo = textureLoad(albedo_tex, pixel, 0);
    let surface = Surface(
        frag.xy, textureLoad(depth_tex, pixel, 0), albedo.a,
        textureLoad(windows_tex, pixel, 0).rgb, textureLoad(lights_tex, pixel, 0).rgb,
    );
    let pools = soft_knee(textureLoad(pools_tex, pixel, 0).rgb, frame.knee.x, frame.knee.y);
    let light = weather_surface(surface, albedo.rgb, pools)
        + surface.windows
        + surface.lights;
    let seen = look_light(surface, water_light(surface, light));
    var color = look_color(surface, tonemap(seen * frame.grade.x));
    color = water_sky(surface, color);
    color = weather_veil(surface, seen, color);
    if (frame.grade.w > 0.5) {
        color = linear_to_srgb(color);
    }
    return vec4<f32>(color, 1.0);
}
