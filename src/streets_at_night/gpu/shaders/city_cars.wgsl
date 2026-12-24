// Moving cars: one pass over every car writes the sprites and pools of those in
// view, in the records sprites.wgsl and city_decals.wgsl read, plus how many
// there are for the indirect draws. The motion is scene/traffic.get_car_poses;
// the light values are gpu/light_table.evaluate. Layouts of CarFrame, Point, Lane
// and Car must match gpu/car_buffers.py.

struct CarFrame {
    view_proj: mat4x4<f32>,
    planes: array<vec4<f32>, 5>,  // view frustum sides and near plane: xyz = inward normal, w = offset (m)
    camera: vec4<f32>,     // xyz = position (m), w = focal length (px) sprites are sized for
    view: vec4<f32>,       // xy = output size (px), z = output width / width sprites are sized for, w = longest shimmer shift (px)
    air: vec4<f32>,        // x = extinction distance (m), y = 1 / glow growth distance (0 = no growth), z = brightness cutoff, w = glow peak share
    head: vec4<f32>,       // xy = brightness range, z = glow radius (m), w = pool strength
    tail: vec4<f32>,       // the same for taillights
    beam: vec4<f32>,       // headlight pool: x = length (m), y = half angle (rad), z = falloff, w = inner fraction
    tail_pool: vec4<f32>,  // x = radius (m), y = inner fraction, z = falloff
    ground: vec4<f32>,     // xy = grid origin, z = spacing (m), w = steepest slope
    sizes: vec4<f32>,      // x = lamp size (m), y = smallest glow (px), z = glow cutoff multiple, w = 1 to match another width
};

struct Point {
    place: vec4<f32>,      // xy, z = meters along the road, w = surface height where raised
    deck: vec4<f32>,       // x = lift above the ground, y = rise per meter toward the left
};

struct Lane {
    road: vec4<f32>,       // x = first point, y = last point, z = length (m), w = fade length at each end (m, 0 = none)
    drive: vec4<f32>,      // x = direction (1 or -1 along the points), y = offset to the left (m)
};

struct Car {
    place: vec4<f32>,      // x = lane, y = start along the road (m), z = lamp separation (m)
    head: vec4<f32>,       // rgb = linear color, w = brightness draw (0-1)
    tail: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cf: CarFrame;
@group(0) @binding(1) var heights: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> points: array<Point>;
@group(0) @binding(3) var<storage, read> lanes: array<Lane>;
@group(0) @binding(4) var<storage, read> cars: array<Car>;
@group(0) @binding(5) var<storage, read> shifts: array<f32>;       // per lane, meters driven within the lap
@group(0) @binding(6) var<storage, read> glow_match: array<f32>;   // see car_buffers.build_glow_match
@group(0) @binding(7) var<storage, read_write> sprites: array<f32>;
@group(0) @binding(8) var<storage, read_write> pools: array<f32>;
@group(0) @binding(9) var<storage, read_write> draws: array<atomic<u32>, 9>;  // two indirect draws: sprites, pools

const SPRITE_FLOATS: u32 = 12u;
const POOL_FLOATS: u32 = 17u;
// models/car.py SIDE_ON_COSINE.
const SIDE_ON_COSINE: f32 = 0.15;
// scene/bridge_decks.py: MIN_LIFT_M, _SHARED_LIFT_M, _SEPARATE_LIFT_M.
const MIN_LIFT_M: f32 = 0.01;
const SHARED_LIFT_M: f32 = 1.5;
const SEPARATE_LIFT_M: f32 = 3.5;
// gpu/light_table.py: DECAL_GROUND_MARGIN_M, DECAL_DECK_MARGIN_M, DECAL_DECK_SLOPE.
const GROUND_MARGIN_M: f32 = 1.0;
const DECK_MARGIN_M: f32 = 2.5;
const DECK_SLOPE: f32 = 0.15;
// city_decals.wgsl wall_light_height.
const WALL_RISE_M: f32 = 6.0;
const WALL_SLOPE: f32 = 0.15;
// Pools reaching fewer pixels than this only flicker as they pass over pixel
// centers; they fade out between the two.
const POOL_GONE_PX: f32 = 0.75;
const POOL_FULL_PX: f32 = 1.5;
// gpu/light_table.py _CORE_EDGE_PX2.
const CORE_EDGE_PX2: f32 = 1.0 / 12.0;
// glow_match covers glows from 2^LO px in steps of 1 / STEPS octaves.
const GLOW_MATCH_LO: f32 = -2.0;
const GLOW_MATCH_STEPS: f32 = 32.0;

fn ground_height(xy: vec2<f32>) -> f32 {
    let last = vec2<i32>(textureDimensions(heights)) - vec2<i32>(1);
    let g = clamp((xy - cf.ground.xy) / cf.ground.z, vec2<f32>(0.0), vec2<f32>(last));
    let cell = min(vec2<i32>(g), last - vec2<i32>(1));
    let uv = g - vec2<f32>(cell);
    let h00 = textureLoad(heights, cell, 0).r;
    let h10 = textureLoad(heights, cell + vec2<i32>(1, 0), 0).r;
    let h01 = textureLoad(heights, cell + vec2<i32>(0, 1), 0).r;
    let h11 = textureLoad(heights, cell + vec2<i32>(1, 1), 0).r;
    let lower = h00 + uv.x * (h10 - h00) + uv.y * (h01 - h00);
    let upper = h11 + (1.0 - uv.x) * (h01 - h11) + (1.0 - uv.y) * (h10 - h11);
    return select(upper, lower, uv.x + uv.y <= 1.0);
}

// Where a car is on its road. z of `deck` is the road's height, if raised there.
struct Pose {
    center: vec2<f32>,
    forward: vec2<f32>,   // along the road's points, not the car
    height: f32,
    lift: f32,
    tilt: f32,
    fade: f32,
};

fn get_pose(car: Car, lane_index: u32) -> Pose {
    let lane = lanes[lane_index];
    let length_m = lane.road.z;
    var along = car.place.y + shifts[lane_index];
    along = select(along, along - length_m, along >= length_m);
    var lo = u32(lane.road.x);
    var hi = u32(lane.road.y);
    while (hi - lo > 1u) {
        let middle = (lo + hi) / 2u;
        if (points[middle].place.z <= along) { lo = middle; } else { hi = middle; }
    }
    let a = points[lo];
    let b = points[hi];
    let share = clamp((along - a.place.z) / max(b.place.z - a.place.z, 1e-6), 0.0, 1.0);
    let step = b.place.xy - a.place.xy;
    var pose: Pose;
    pose.forward = step / max(length(step), 1e-6);
    pose.center = mix(a.place.xy, b.place.xy, share)
        + vec2<f32>(-pose.forward.y, pose.forward.x) * lane.drive.y;
    pose.height = mix(a.place.w, b.place.w, share);
    pose.lift = mix(a.deck.x, b.deck.x, share);
    pose.tilt = mix(a.deck.y, b.deck.y, share);
    pose.fade = 1.0;
    if (lane.road.w > 0.0) {
        pose.fade = smoothstep(0.0, lane.road.w, min(along, length_m - along));
    }
    return pose;
}

// Height under a point `across` meters left of the road's center.
fn surface_height(pose: Pose, xy: vec2<f32>, across: f32) -> f32 {
    if (pose.lift > MIN_LIFT_M) {
        return pose.height + across * pose.tilt;
    }
    return ground_height(xy);
}

fn is_in_view(center: vec3<f32>, radius: f32) -> bool {
    for (var i = 0; i < 5; i = i + 1) {
        if (dot(cf.planes[i].xyz, center) + cf.planes[i].w < -radius) {
            return false;
        }
    }
    return true;
}

fn write_sprite(position: vec3<f32>, color: vec3<f32>, glow_m: f32, brightness: f32, distance: f32) {
    if (brightness < cf.air.z) {
        return;
    }
    let to_px = cf.camera.w / distance;
    var core_px = max(1.0, cf.sizes.x * to_px * brightness);
    var core = brightness;
    var glow_px = glow_m * (1.0 + distance * cf.air.y) * to_px;
    glow_px = select(glow_px, 0.0, glow_px < cf.sizes.y);
    var peak = cf.air.w * brightness;
    if (cf.sizes.w > 0.0) {  // light_table._match_reference_frame
        let scale = cf.view.z;
        let drawn = max(1.0, core_px * scale);
        core *= scale * scale * (core_px * core_px + CORE_EDGE_PX2) / (drawn * drawn + CORE_EDGE_PX2);
        core_px = drawn;
        if (glow_px > 0.0) {
            let place = clamp(
                (log2(glow_px) - GLOW_MATCH_LO) * GLOW_MATCH_STEPS, 0.0,
                f32(arrayLength(&glow_match)) - 1.001);
            let below = u32(place);
            peak *= scale * scale * mix(glow_match[below], glow_match[below + 1u], fract(place));
            glow_px *= scale;
        }
    }

    // Off screen, glow and shimmer included? sprites.wgsl sizes its quads the same way.
    let clip = cf.view_proj * vec4<f32>(position, 1.0);
    if (clip.w <= 0.0) {
        return;
    }
    let widest = floor(max(cf.view.x, cf.view.y) / 2.0);
    let extent = max(floor(core_px) + 2.0, min(floor(glow_px * cf.sizes.z) + 2.0, widest)) + cf.view.w + 2.0;
    let edge = vec2<f32>(1.0) + 2.0 * extent / cf.view.xy;
    if (any(abs(clip.xy / clip.w) > edge)) {
        return;
    }

    let o = atomicAdd(&draws[1], 1u) * SPRITE_FLOATS;
    sprites[o] = position.x;
    sprites[o + 1u] = position.y;
    sprites[o + 2u] = position.z;
    sprites[o + 3u] = 0.0;
    sprites[o + 4u] = color.r;
    sprites[o + 5u] = color.g;
    sprites[o + 6u] = color.b;
    sprites[o + 7u] = core_px;
    sprites[o + 8u] = core;
    sprites[o + 9u] = glow_px;
    sprites[o + 10u] = peak;
    sprites[o + 11u] = 0.0;
}

// kind 2 = round (taillights), 3 = beam; a and b as in PoolLight (pool_falloff.wgsl).
fn write_pool(
    position: vec3<f32>, kind: f32, color: vec3<f32>, strength: f32, distance: f32, reach: f32,
    a: vec4<f32>, b: vec2<f32>, lift: f32,
) {
    let reach_px = reach / distance * cf.camera.w * cf.view.z;
    let peak = strength * smoothstep(POOL_GONE_PX, POOL_FULL_PX, reach_px);
    if (peak <= 0.0) {
        return;
    }
    let raised = clamp((lift - SHARED_LIFT_M) / (SEPARATE_LIFT_M - SHARED_LIFT_M), 0.0, 1.0);
    var half_height = GROUND_MARGIN_M + reach * cf.ground.w;
    if (raised > 0.0) {
        half_height = max(half_height, DECK_MARGIN_M + reach * DECK_SLOPE);
    }
    let tallest = max(half_height, WALL_RISE_M + WALL_SLOPE * reach);
    if (!is_in_view(position, length(vec3<f32>(reach, reach, tallest)))) {
        return;
    }
    let o = atomicAdd(&draws[5], 1u) * POOL_FLOATS;
    pools[o] = position.x;
    pools[o + 1u] = position.y;
    pools[o + 2u] = position.z;
    pools[o + 3u] = kind;
    pools[o + 4u] = color.r;
    pools[o + 5u] = color.g;
    pools[o + 6u] = color.b;
    pools[o + 7u] = peak;
    pools[o + 8u] = a.x;
    pools[o + 9u] = a.y;
    pools[o + 10u] = a.z;
    pools[o + 11u] = a.w;
    pools[o + 12u] = b.x;
    pools[o + 13u] = b.y;
    pools[o + 14u] = position.z;
    pools[o + 15u] = half_height;
    pools[o + 16u] = raised;
}

@compute @workgroup_size(64)
fn drive_cars(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&cars)) {
        return;
    }
    let car = cars[id.x];
    let lane_index = u32(car.place.x);
    let lane = lanes[lane_index];
    let pose = get_pose(car, lane_index);
    let left = vec2<f32>(-pose.forward.y, pose.forward.x);
    let heading = pose.forward * lane.drive.x;

    let center = vec3<f32>(pose.center, surface_height(pose, pose.center, lane.drive.y));
    let center_distance = length(cf.camera.xyz - center);
    let head_brightness = mix(cf.head.x, cf.head.y, car.head.w) * pose.fade;
    write_pool(
        center, 3.0, car.head.rgb,
        cf.head.w * head_brightness * exp(-center_distance / cf.air.x), center_distance, cf.beam.x,
        vec4<f32>(heading, cf.beam.x, cf.beam.y), cf.beam.zw, pose.lift);

    // models/car.get_facing
    let to_camera = cf.camera.xy - pose.center;
    let cosine = dot(heading, to_camera) / max(length(to_camera), 1e-6);
    let shows_headlights = cosine > 0.0;
    let share = smoothstep(0.0, SIDE_ON_COSINE, abs(cosine));
    let tail_brightness = mix(cf.tail.x, cf.tail.y, car.tail.w) * pose.fade;
    let brightness = share * select(tail_brightness, head_brightness, shows_headlights);
    let color = select(car.tail.rgb, car.head.rgb, shows_headlights);
    let glow_m = select(cf.tail.z, cf.head.z, shows_headlights);
    for (var side = -0.5; side < 1.0; side += 1.0) {
        let across = side * car.place.z;
        let xy = pose.center + left * across;
        let lamp = vec3<f32>(xy, surface_height(pose, xy, lane.drive.y + across));
        let distance = length(cf.camera.xyz - lamp);
        let seen = brightness * exp(-distance / cf.air.x);
        write_sprite(lamp, color, glow_m, seen, distance);
        if (!shows_headlights) {
            write_pool(
                lamp, 2.0, color, cf.tail.w * seen, distance, cf.tail_pool.x,
                cf.tail_pool, vec2<f32>(0.0), pose.lift);
        }
    }
}
