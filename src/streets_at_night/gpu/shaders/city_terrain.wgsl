// The ground: one terrain surface, painted per pixel. Needs city_common.wgsl.
//
// The terrain grid is drawn as one triangle strip per grid row, heights read
// from a texture. Each cell's two triangles split along the diagonal from its
// (col + 1, row) corner to its (col, row + 1) corner, the same triangles
// models/terrain.Terrain.get_heights interpolates on. Each pixel then takes
// its zone color from a top-down color map and paints every road segment its
// cell lists over it, so roads are part of the ground, never a second surface.
// Albedo alpha 1 marks ground; the pool decals light only those pixels.

struct TerrainParams {
    grid: vec4<f32>,        // xy = origin (m), z = spacing (m), w = columns
    zone_box: vec4<f32>,    // xy = south-west corner, zw = north-east corner (m)
    ground: vec4<f32>,      // rgb = linear color outside every zone
    roads: vec4<f32>,       // xy = road grid origin (m), z = cell size (m), w = columns
    roads2: vec4<f32>,      // x = road grid rows
};

struct RoadSegment {
    ends: vec4<f32>,        // xy = p0, zw = p1 (m)
    half_color: vec4<f32>,  // x = half width (m), yzw = linear color
};

@group(1) @binding(0) var<uniform> terrain: TerrainParams;
@group(1) @binding(1) var heights: texture_2d<f32>;
@group(1) @binding(2) var zone_map: texture_2d<f32>;
@group(1) @binding(3) var zone_sampler: sampler;
@group(1) @binding(4) var<storage, read> road_segments: array<RoadSegment>;
@group(1) @binding(5) var<storage, read> road_starts: array<u32>;
@group(1) @binding(6) var<storage, read> road_items: array<u32>;

struct TerrainOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
};

struct TerrainTargets {
    @location(0) albedo: vec4<f32>,
    @location(1) window: vec4<f32>,
};

// Instance = grid row; vertices alternate between that row and the next,
// left to right.
@vertex
fn vs_terrain(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) row: u32,
) -> TerrainOut {
    let col = vertex_index / 2u;
    let grid_row = row + vertex_index % 2u;
    let height = textureLoad(heights, vec2<i32>(i32(col), i32(grid_row)), 0).r;
    let xy = terrain.grid.xy + vec2<f32>(f32(col), f32(grid_row)) * terrain.grid.z;
    var out: TerrainOut;
    out.world = vec3<f32>(xy, height);
    out.clip = frame.view_proj * vec4<f32>(out.world, 1.0);
    return out;
}

// Zone color under a point; the map is premultiplied (empty texels are 0).
fn zone_color(xy: vec2<f32>) -> vec3<f32> {
    let box = terrain.zone_box;
    let uv = vec2<f32>((xy.x - box.x) / (box.z - box.x), (box.w - xy.y) / (box.w - box.y));
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
        return terrain.ground.rgb;
    }
    let zone = textureSampleLevel(zone_map, zone_sampler, uv, 0.0);
    return terrain.ground.rgb * (1.0 - zone.a) + zone.rgb;
}

// Paint the roads listed in this point's cell, in draw order. A road is never
// narrower than half a pixel each side, so far roads stay visible as thin
// lines; edges are anti-aliased over one pixel.
fn paint_roads(base: vec3<f32>, xy: vec2<f32>, pixel_m: f32) -> vec3<f32> {
    let cell = floor((xy - terrain.roads.xy) / terrain.roads.z);
    if (cell.x < 0.0 || cell.y < 0.0 || cell.x >= terrain.roads.w || cell.y >= terrain.roads2.x) {
        return base;
    }
    let index = u32(cell.y) * u32(terrain.roads.w) + u32(cell.x);
    let min_half = 0.5 * pixel_m;
    var color = base;
    for (var k = road_starts[index]; k < road_starts[index + 1u]; k = k + 1u) {
        let segment = road_segments[road_items[k]];
        let a = segment.ends.xy;
        let ab = segment.ends.zw - a;
        let t = clamp(dot(xy - a, ab) / dot(ab, ab), 0.0, 1.0);
        let d = length(xy - (a + ab * t));
        let half_width = max(segment.half_color.x, min_half);
        let cover = clamp((half_width - d) / pixel_m + 0.5, 0.0, 1.0);
        color = mix(color, segment.half_color.yzw, cover);
    }
    return color;
}

@fragment
fn fs_terrain(in: TerrainOut) -> TerrainTargets {
    let pixel_m = length(frame.camera.xyz - in.world) / frame.camera.w;
    var out: TerrainTargets;
    out.albedo = vec4<f32>(paint_roads(zone_color(in.world.xy), in.world.xy, pixel_m), 1.0);
    out.window = vec4<f32>(0.0);
    return out;
}

// --- zone map (rendered once per geometry) ---------------------------------

struct ZoneOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_zone_map(@location(0) position: vec2<f32>, @location(1) color: vec3<f32>) -> ZoneOut {
    var out: ZoneOut;
    out.clip = vec4<f32>(position, 0.0, 1.0);
    out.color = color;
    return out;
}

@fragment
fn fs_zone_map(in: ZoneOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}
