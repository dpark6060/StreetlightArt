// Buildings in the water: from each water pixel, a few rays go where its ripples
// reflect, through the finished picture's depth. Needs city_common.wgsl,
// pool_falloff.wgsl (soft_knee) and city_waves.wgsl.
//
// Each pixel of a 4 by 4 block picks other rays, and city_water_full.wgsl averages them.
// What is out of the picture, or behind something in it, isn't reflected.

@group(0) @binding(1) var albedo_tex: texture_2d<f32>;
@group(0) @binding(2) var pools_tex: texture_2d<f32>;
@group(0) @binding(3) var windows_tex: texture_2d<f32>;
@group(0) @binding(5) var depth_tex: texture_depth_2d;

const BLOCK: u32 = 16u;  // pixels in one
const STEPS: i32 = 24;
const REFINE_STEPS: i32 = 4;

// Nothing taller than this is reflected, or farther than this from the water (m).
const TALLEST_M: f32 = 600.0;
const FARTHEST_M: f32 = 6000.0;

// A surface is taken to be this thick, and a share of its distance more (m).
const THICKNESS_M: f32 = 40.0;
const THICKNESS_SHARE: f32 = 0.02;

@vertex
fn vs_mirror(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    let corner = vec2<f32>(f32((vertex_index << 1u) & 2u), f32(vertex_index & 2u));
    return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
}

// Pixel (xy) and depth (z) of a point in front of the camera.
fn to_pixel(clip: vec4<f32>) -> vec3<f32> {
    let ndc = clip.xyz / clip.w;
    return vec3<f32>(
        (0.5 + 0.5 * ndc.x) * frame.viewport.x, (0.5 - 0.5 * ndc.y) * frame.viewport.y, ndc.z);
}

// Order of a pixel in its block: neighbors are far apart in it.
fn get_block_order(pixel: vec2<u32>) -> u32 {
    let x = pixel.x & 3u;
    let y = pixel.y & 3u;
    let mixed = x ^ y;
    return ((mixed & 1u) << 3u) | ((y & 1u) << 2u) | (mixed & 2u) | (y >> 1u);
}

// Is a surface in front of a ray, but not so far that the ray passes behind it?
fn is_hit(at: vec3<f32>) -> bool {
    let surface = textureLoad(depth_tex, vec2<i32>(at.xy), 0);
    if (surface <= at.z) {
        return false;
    }
    let ray_m = length(world_from_depth(at.xy, at.z) - frame.camera.xyz);
    let surface_m = length(world_from_depth(at.xy, surface) - frame.camera.xyz);
    let gap = ray_m - surface_m;
    return gap > 0.001 * ray_m && gap < THICKNESS_M + THICKNESS_SHARE * ray_m;
}

// Pixel (xy) and depth (z) where a ray meets something; w = 0 if it leaves for the sky.
fn find_hit(start: vec3<f32>, dir: vec3<f32>, offset: f32) -> vec4<f32> {
    let first = frame.view_proj * vec4<f32>(start, 1.0);
    let along = frame.view_proj * vec4<f32>(dir, 0.0);
    var reach = min(TALLEST_M / dir.z, FARTHEST_M);
    if (along.w < 0.0) {
        reach = min(reach, -0.9 * first.w / along.w);  // toward the camera, but not past it
    }
    let origin = to_pixel(first);
    let span = to_pixel(first + along * reach) - origin;
    // Straight in the picture too, and depth changes evenly along it: stop at its edge.
    let edge = select(vec2<f32>(0.0), frame.viewport.xy, span.xy > vec2<f32>(0.0));
    let to_edge = (edge - origin.xy) / select(span.xy, vec2<f32>(1e-6), abs(span.xy) < vec2<f32>(1e-6));
    let whole = clamp(min(to_edge.x, to_edge.y), 0.0, 1.0) * 0.999;

    var before = 0.0;
    for (var i = 0; i < STEPS; i = i + 1) {
        // Short steps first: most of what water reflects stands near it.
        let share = (f32(i) + offset) / f32(STEPS);
        var at = whole * share * share;
        if (is_hit(origin + span * at)) {
            for (var j = 0; j < REFINE_STEPS; j = j + 1) {
                let middle = 0.5 * (before + at);
                if (is_hit(origin + span * middle)) {
                    at = middle;
                } else {
                    before = middle;
                }
            }
            return vec4<f32>(origin + span * at, 1.0);
        }
        before = at;
    }
    return vec4<f32>(0.0);
}

// A ray's light from what it meets at a pixel, and 1 in w unless that is water. Water
// sees the underside of the ground, roofs and bridges, which are dark.
fn read_light(pixel: vec2<i32>) -> vec4<f32> {
    let albedo = textureLoad(albedo_tex, pixel, 0);
    if (albedo.a == WATER_SURFACE) {
        return vec4<f32>(0.0);
    }
    if (albedo.a < WALL_SURFACE - 3.5) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let pools = soft_knee(textureLoad(pools_tex, pixel, 0).rgb, frame.knee.x, frame.knee.y);
    return vec4<f32>(albedo.rgb + pools + textureLoad(windows_tex, pixel, 0).rgb, 1.0);
}

// rgb = light of buildings, by how much of it is reflected; a = 1 on water, plus the
// share of its reflection that isn't sky.
@fragment
fn fs_mirror(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(frag.xy);
    if (textureLoad(albedo_tex, pixel, 0).a != WATER_SURFACE) {
        return vec4<f32>(0.0);
    }
    let world = world_from_depth(frag.xy, textureLoad(depth_tex, pixel, 0));
    let to_camera = normalize(frame.camera.xyz - world);
    let ripples = read_ripples(world, 1.0);
    let order = get_block_order(vec2<u32>(frag.xy));
    var light = vec3<f32>(0.0);
    var hidden = 0.0;
    var total = 0.0;
    let rays = u32(water.wind.w);
    for (var ray = 0u; ray < rays; ray = ray + 1u) {
        let slope = pick_slope(ripples, ray * BLOCK + order, f32(rays * BLOCK));
        let normal = get_normal(slope);
        let share = get_fresnel(dot(normal, to_camera));
        let hit = find_hit(world, reflect_up(to_camera, normal), (f32(order) + 0.5) / f32(BLOCK));
        total += share;
        if (hit.w > 0.0) {
            let found = read_light(vec2<i32>(hit.xy));
            light += share * found.rgb;
            hidden += share * found.a;
        }
    }
    let gain = water.gains.x * water.gains.y / f32(rays);
    return vec4<f32>(light * gain, 1.0 + hidden / total);
}
