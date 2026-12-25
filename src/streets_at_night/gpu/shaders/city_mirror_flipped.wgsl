// Buildings in the water as the picture flipped about the shoreline, broken up by the
// ripples. A flip alone puts everything at the shore, so each ray then moves to where
// the picture's depth says the thing it found stands. Needs city_mirror.wgsl and what
// that needs.

@group(3) @binding(3) var shore_tex: texture_2d<i32>;  // rows, from city_shore_rows.wgsl

// Times a ray moves to where the thing it found stands.
const MOVES: i32 = 2;

// Distance over the water to the shore above a pixel, or -1 without one.
fn get_shore_distance(pixel: vec2<i32>, world: vec3<f32>) -> f32 {
    let texel = min(pixel / i32(water.gains.w), vec2<i32>(textureDimensions(shore_tex)) - 1);
    let row = textureLoad(shore_tex, texel, 0).x;
    if (row < 0) {
        return -1.0;
    }
    let shore = get_texel_pixel(vec2<i32>(texel.x, row));
    let depth = textureLoad(depth_tex, shore, 0);
    if (depth <= SKY_DEPTH) {
        return -1.0;
    }
    return length(world_from_depth(vec2<f32>(shore) + 0.5, depth).xy - world.xy);
}

// What the picture shows of a point: its pixel (xy), depth (z), and 1 in w, or 0 when it
// is out of the picture or in the sky.
fn look_at(point: vec3<f32>) -> vec4<f32> {
    let clip = frame.view_proj * vec4<f32>(point, 1.0);
    if (clip.w <= 0.0) {
        return vec4<f32>(0.0);
    }
    let at = to_pixel(clip).xy;
    if (any(at < vec2<f32>(0.0)) || any(at >= frame.viewport.xy)) {
        return vec4<f32>(0.0);
    }
    let depth = textureLoad(depth_tex, vec2<i32>(at), 0);
    return vec4<f32>(at, depth, select(0.0, 1.0, depth > SKY_DEPTH));
}

// Like find_hit, for a ray that first looks at a distance over the water.
fn find_flipped(world: vec3<f32>, dir: vec3<f32>, shore_m: f32) -> vec4<f32> {
    let per_m = dir / max(length(dir.xy), 1e-4);
    var away = shore_m;
    for (var moved = 0; moved <= MOVES; moved = moved + 1) {
        if (away > FARTHEST_M || per_m.z * away > TALLEST_M) {
            return vec4<f32>(0.0);
        }
        let seen = look_at(world + per_m * away);
        if (seen.w == 0.0) {
            return vec4<f32>(0.0);
        }
        let stands = length(world_from_depth(seen.xy, seen.z).xy - world.xy);
        if (moved == MOVES) {
            // Far behind the ray's end: the ray ends in open air in front of it.
            let is_open = stands > away + THICKNESS_M + THICKNESS_SHARE * away;
            return select(seen, vec4<f32>(0.0), is_open);
        }
        away = stands;
    }
    return vec4<f32>(0.0);
}

// As fs_mirror.
@fragment
fn fs_mirror_flipped(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(frag.xy);
    if (textureLoad(albedo_tex, pixel, 0).a != WATER_SURFACE) {
        return vec4<f32>(0.0);
    }
    let world = world_from_depth(frag.xy, textureLoad(depth_tex, pixel, 0));
    let shore_m = get_shore_distance(pixel, world);
    if (shore_m < 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let to_camera = normalize(frame.camera.xyz - world);
    let ripples = read_ripples(world, 1.0);
    let order = get_block_order(vec2<u32>(frag.xy));
    let rays = u32(water.wind.w);
    var light = vec3<f32>(0.0);
    var hidden = 0.0;
    var total = 0.0;
    for (var ray = 0u; ray < rays; ray = ray + 1u) {
        let normal = get_normal(pick_slope(ripples, ray * BLOCK + order, f32(rays * BLOCK)));
        let share = get_fresnel(dot(normal, to_camera));
        total += share;
        let hit = find_flipped(world, reflect_up(to_camera, normal), shore_m);
        if (hit.w > 0.0) {
            let found = read_light(vec2<i32>(hit.xy));
            light += share * found.rgb;
            hidden += share * found.a;
        }
    }
    let gain = water.gains.x * water.gains.y / f32(rays);
    return vec4<f32>(light * gain, 1.0 + hidden / total);
}
