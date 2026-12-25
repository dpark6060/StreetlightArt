// The ground of a city with water: as fs_terrain, with water marked in the albedo's
// alpha. Needs city_common.wgsl and city_terrain.wgsl.

struct Shore {
    box: vec4<f32>,    // xy = south-west corner of the water map, zw = north-east corner (m)
    color: vec4<f32>,  // rgb = linear color of the water itself
};

@group(2) @binding(0) var<uniform> shore: Shore;
@group(2) @binding(1) var water_map: texture_2d<f32>;  // 1 on water
@group(2) @binding(2) var water_map_sampler: sampler;

fn is_water(xy: vec2<f32>) -> bool {
    let box = shore.box;
    let uv = vec2<f32>((xy.x - box.x) / (box.z - box.x), (box.w - xy.y) / (box.w - box.y));
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
        return false;
    }
    return textureSampleLevel(water_map, water_map_sampler, uv, 0.0).r > 0.5;
}

@fragment
fn fs_terrain_water(in: TerrainOut) -> TerrainTargets {
    let xy = in.world.xy;
    let pixel_m = length(frame.camera.xyz - in.world) / frame.camera.w;
    let has_water = is_water(xy);
    var ground: vec3<f32>;
    if (has_water) {
        ground = shore.color.rgb;
    } else {
        ground = zone_color(xy);
    }
    let painted = paint_roads(ground, xy, pixel_m);
    // A road over water is a bridge.
    let is_open = has_water && all(painted == ground);
    var out: TerrainTargets;
    out.albedo = vec4<f32>(painted, select(1.0, WATER_SURFACE, is_open));
    out.window = vec4<f32>(0.0);
    return out;
}
