// Lights that stand still, seen from this frame's camera: dims each by its distance and
// writes those in view as the records sprites.wgsl, city_decals.wgsl and
// city_streaks.wgsl read, plus how many there are for the indirect draws. The values are
// gpu/light_table.evaluate's. Needs city_light_records.wgsl.

// Members must match gpu/fixed_lights.LIGHT_BLOCK (tests/test_uniform_block.py checks).
struct LightFrame {
    view_proj: mat4x4<f32>,
    planes: array<vec4<f32>, 5>,  // view frustum sides and near plane: xyz = inward normal, w = offset (m)
    camera: vec4<f32>,     // xyz = position (m), w = focal length (px) sprites are sized for
    view: vec4<f32>,       // xy = output size (px), z = output width / width sprites are sized for, w = longest shimmer shift (px)
    air: vec4<f32>,        // x = extinction distance (m), y = 1 / glow growth distance (0 = no growth), z = brightness cutoff, w = glow peak share
    sizes: vec4<f32>,      // x = extinction of rain and snow (per m), y = smallest glow (px), z = glow cutoff multiple, w = 1 to match another width
};

struct Lamp {
    place: vec4<f32>,      // xyz, w = height of the water it shows in
    color: vec4<f32>,      // linear, w = brightness
    size: vec4<f32>,       // x = core (m), y = glow (m), z = 1 if it shows in water
};

@group(0) @binding(0) var<uniform> cf: LightFrame;
@group(0) @binding(1) var<storage, read> glow_match: array<f32>;  // see car_buffers.build_glow_match
@group(0) @binding(2) var<storage, read> lamps: array<Lamp>;
@group(0) @binding(3) var<storage, read> all_pools: array<f32>;   // records whose peak isn't dimmed yet
@group(0) @binding(4) var<storage, read_write> sprites: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> streaks: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> pools: array<f32>;
@group(0) @binding(7) var<storage, read_write> draws: array<atomic<u32>, 13>;  // sprites, pools, streaks

const POOL_FLOATS: u32 = 17u;
const DIRECTIONAL: f32 = 3.0;
// city_decals.wgsl wall_light_height.
const WALL_RISE_M: f32 = 6.0;
const WALL_SLOPE: f32 = 0.15;

@compute @workgroup_size(64)
fn see_lamps(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&lamps)) {
        return;
    }
    let lamp = lamps[id.x];
    let distance = length(cf.camera.xyz - lamp.place.xyz);
    let brightness = lamp.color.w * exp(-distance / cf.air.x - distance * cf.sizes.x);
    if (brightness < cf.air.z) {
        return;
    }
    let look = get_look(lamp.size.x, lamp.size.y, brightness, distance);
    let color = vec4<f32>(lamp.color.rgb, look.core_px);
    let light = vec4<f32>(look.core, look.glow_px, look.peak, 0.0);
    if (is_lamp_in_view(lamp.place.xyz, look)) {
        let at = 3u * atomicAdd(&draws[1], 1u);
        sprites[at] = lamp.place;
        sprites[at + 1u] = color;
        sprites[at + 2u] = light;
    }
    // Water can show a lamp that is out of view itself.
    if (lamp.size.z > 0.0) {
        let at = 3u * atomicAdd(&draws[10], 1u);
        streaks[at] = lamp.place;
        streaks[at + 1u] = color;
        streaks[at + 2u] = light;
    }
}

@compute @workgroup_size(64)
fn see_pools(@builtin(global_invocation_id) id: vec3<u32>) {
    let first = id.x * POOL_FLOATS;
    if (first >= arrayLength(&all_pools)) {
        return;
    }
    let place = vec3<f32>(all_pools[first], all_pools[first + 1u], all_pools[first + 2u]);
    let stretch = length(vec2<f32>(all_pools[first + 12u], all_pools[first + 13u]));
    let reach = select(
        all_pools[first + 8u] * max(1.0, stretch), all_pools[first + 10u],
        all_pools[first + 3u] == DIRECTIONAL);
    let ground_z = all_pools[first + 14u];
    let half_height = max(
        max(all_pools[first + 15u], WALL_RISE_M + WALL_SLOPE * reach), place.z - ground_z);
    if (!is_in_view(vec3<f32>(place.xy, ground_z), length(vec3<f32>(reach, reach, half_height)))) {
        return;
    }
    let at = POOL_FLOATS * atomicAdd(&draws[5], 1u);
    for (var i = 0u; i < POOL_FLOATS; i = i + 1u) {
        pools[at + i] = all_pools[first + i];
    }
    pools[at + 7u] *= exp(-length(cf.camera.xyz - place) / cf.air.x);
}
