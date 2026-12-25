// Buildings in the water with few rays: a texel stands for several pixels, and each of
// its rays for many. What those many would meet is read from smaller copies of the
// picture. Needs city_mirror.wgsl and what that needs.

// The larger copy (fs_halve), or the ripples from city_ripples.wgsl (fs_mirror_fast).
@group(3) @binding(3) var source_tex: texture_2d<f32>;
@group(3) @binding(4) var copies_tex: texture_2d<f32>;
@group(3) @binding(5) var copies_sampler: sampler;

// Sets of rays a texel picks from.
const RAY_SETS: u32 = 16u;

// Share of the ripples' spread one ray covers. Lower glitters more, higher blurs.
const SMOOTH: f32 = 0.4;

// Streaks are at least this share as wide as they are long.
const LEAST_WIDTH: f32 = 0.06;

// Steps of this share of a whole spread evenly, however many there are.
const GOLDEN_SHARE: f32 = 0.618034;

// The first copy: what a ray would find here, averaged over 2 by 2 pixels.
@fragment
fn fs_seen(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let last = vec2<i32>(frame.viewport.xy) - 1;
    var sum = vec4<f32>(0.0);
    for (var i = 0; i < 4; i = i + 1) {
        let pixel = min(2 * vec2<i32>(frag.xy) + vec2<i32>(i & 1, i >> 1u), last);
        if (textureLoad(depth_tex, pixel, 0) > SKY_DEPTH) {
            sum += read_light(pixel);
        }
    }
    return 0.25 * sum;
}

// Each copy after it: the average of 2 by 2 texels of the one before.
@fragment
fn fs_halve(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let last = vec2<i32>(textureDimensions(source_tex)) - 1;
    var sum = vec4<f32>(0.0);
    for (var i = 0; i < 4; i = i + 1) {
        let texel = min(2 * vec2<i32>(frag.xy) + vec2<i32>(i & 1, i >> 1u), last);
        sum += textureLoad(source_tex, texel, 0);
    }
    return 0.25 * sum;
}

// The picture around a hit, over the pixels that rays off the other ripples would meet.
// Ripples turn a ray mostly up and down, so that is a strip along its way.
fn read_strip(hit: vec3<f32>, start: vec2<f32>, world: vec3<f32>, spread: f32) -> vec4<f32> {
    let hit_world = world_from_depth(hit.xy, hit.z);
    let to_camera = frame.camera.xyz - world;
    // A ripple turns a ray by twice its slope.
    let turned_px = sqrt(2.0 * spread) * frame.camera.w * length(hit_world - world)
        / length(hit_world - frame.camera.xyz);
    let long = max(SMOOTH * turned_px, 2.0);
    let wide = max(long * max(to_camera.z / length(to_camera), LEAST_WIDTH), 2.0);
    let along = normalize(hit.xy - start + vec2<f32>(0.0, 1e-3));
    let copied = 2.0 * vec2<f32>(textureDimensions(copies_tex));
    return textureSampleGrad(
        copies_tex, copies_sampler, hit.xy / copied,
        along * long / copied, vec2<f32>(-along.y, along.x) * wide / copied);
}

// The set of rays of a texel, without a pattern: a repeating one shows as a grid of
// dots, where this looks like glitter. It stays the same from frame to frame.
fn get_ray_set(texel: vec2<u32>) -> u32 {
    var hash = texel.x * 1664525u + texel.y * 1013904223u + 12345u;
    hash = ((hash >> ((hash >> 28u) + 4u)) ^ hash) * 277803737u;
    return (((hash >> 22u) ^ hash) >> 8u) % RAY_SETS;
}

// As fs_mirror, for a texel.
@fragment
fn fs_mirror_fast(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let texel = vec2<i32>(frag.xy);
    let read = textureLoad(source_tex, texel, 0);
    if (read.z == 0.0) {
        return vec4<f32>(0.0);
    }
    let ripples = Ripples(read.xy, read.z);
    let pixel = get_texel_pixel(texel);
    let start = vec2<f32>(pixel) + 0.5;
    let world = world_from_depth(start, textureLoad(depth_tex, pixel, 0));
    let to_camera = normalize(frame.camera.xyz - world);
    let ray_set = get_ray_set(vec2<u32>(texel));
    let rays = u32(water.wind.w);
    var light = vec3<f32>(0.0);
    var hidden = 0.0;
    var total = 0.0;
    for (var ray = 0u; ray < rays; ray = ray + 1u) {
        let normal = get_normal(
            pick_slope(ripples, ray * RAY_SETS + ray_set, f32(rays * RAY_SETS)));
        let share = get_fresnel(dot(normal, to_camera));
        total += share;
        // Each ray looks at other distances, so what one steps over another finds.
        let offset = fract((f32(ray_set) + 0.5) / f32(RAY_SETS) + f32(ray) * GOLDEN_SHARE);
        let hit = find_hit(world, reflect_up(to_camera, normal), offset);
        if (hit.w > 0.0) {
            let found = read_strip(hit.xyz, start, world, ripples.spread);
            light += share * found.rgb;
            hidden += share * found.a;
        }
    }
    let gain = water.gains.x * water.gains.y / f32(rays);
    return vec4<f32>(light * gain, 1.0 + hidden / total);
}
