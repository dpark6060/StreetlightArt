// Ground pools as deferred decals. Needs city_common.wgsl + pool_falloff.wgsl.
//
// Each pooled light draws the front faces of a box around its pool: the pool
// square, from below to above the ground at the light (b.z), tall enough
// (b.w each way) for the steepest terrain to stay inside it. Every covered
// pixel reconstructs its world position from the scene depth and is lit only
// if the surface there is ground (albedo alpha 1, written by the terrain) or the
// top of a raised road (alpha 1 plus its raised share, up to 2), so pools never
// paint onto buildings in front of them. The walls of bridges and approaches
// (alpha -1 or less) take a small share, see wall_match. Buildings take one too
// while their reflectance is above 0 (alpha ROOF_SURFACE and up), see
// building_match. One side of the box only (the back while buildings are lit, so
// a camera inside a box still sees its light): each pixel is lit once. Pools
// accumulate additively; the soft knee is applied to the sum in the composite pass.

@group(0) @binding(1) var scene_depth: texture_depth_2d;
@group(0) @binding(2) var scene_albedo: texture_2d<f32>;
@group(0) @binding(3) var scene_windows: texture_2d<f32>;  // alpha on deck walls: facing angle

// How strongly walls of bridges and approaches catch a pool, against the ground.
const WALL_LIGHT_SHARE: f32 = 0.4;
// Light at a wall's foot fades out this far up it. Shared with
// rendering/building_light.py, as is WALL_SLOPE.
const WALL_RISE_M: f32 = 6.0;
// Light from the road on top fades out this far down the wall.
const WALL_SPILL_M: f32 = 2.5;
// A wall this far from a light may stand this much higher or lower per meter.
const WALL_SLOPE: f32 = 0.15;
// How strongly building walls catch pole lights, on top of the physical ratio in
// building_match. A look setting, shared with rendering/building_light.py.
const POLE_WALL_GAIN: f32 = 2.0;

struct DecalOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) pos_kind: vec4<f32>,
    @location(1) color_peak: vec4<f32>,
    @location(2) a: vec4<f32>,
    @location(3) b: vec4<f32>,
    @location(4) @interpolate(flat) raised: f32,
};

fn pool_reach(light: PoolLight) -> f32 {
    if (light.pos_kind.w == 3.0) {
        return light.a.z;  // directional cone length
    }
    return light.a.x;      // pool radius
}

// Unit box corner for a vertex: two triangles per face, counter-clockwise seen
// from outside.
fn box_corner(vertex_index: u32) -> vec3<f32> {
    var corners = array<vec3<f32>, 36>(
        vec3<f32>(-1.0, -1.0, 1.0), vec3<f32>(1.0, -1.0, 1.0), vec3<f32>(1.0, 1.0, 1.0),
        vec3<f32>(-1.0, -1.0, 1.0), vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(-1.0, 1.0, 1.0),
        vec3<f32>(-1.0, -1.0, -1.0), vec3<f32>(-1.0, 1.0, -1.0), vec3<f32>(1.0, 1.0, -1.0),
        vec3<f32>(-1.0, -1.0, -1.0), vec3<f32>(1.0, 1.0, -1.0), vec3<f32>(1.0, -1.0, -1.0),
        vec3<f32>(1.0, -1.0, -1.0), vec3<f32>(1.0, 1.0, -1.0), vec3<f32>(1.0, 1.0, 1.0),
        vec3<f32>(1.0, -1.0, -1.0), vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(1.0, -1.0, 1.0),
        vec3<f32>(-1.0, -1.0, -1.0), vec3<f32>(-1.0, -1.0, 1.0), vec3<f32>(-1.0, 1.0, 1.0),
        vec3<f32>(-1.0, -1.0, -1.0), vec3<f32>(-1.0, 1.0, 1.0), vec3<f32>(-1.0, 1.0, -1.0),
        vec3<f32>(-1.0, 1.0, -1.0), vec3<f32>(-1.0, 1.0, 1.0), vec3<f32>(1.0, 1.0, 1.0),
        vec3<f32>(-1.0, 1.0, -1.0), vec3<f32>(1.0, 1.0, 1.0), vec3<f32>(1.0, 1.0, -1.0),
        vec3<f32>(-1.0, -1.0, -1.0), vec3<f32>(1.0, -1.0, -1.0), vec3<f32>(1.0, -1.0, 1.0),
        vec3<f32>(-1.0, -1.0, -1.0), vec3<f32>(1.0, -1.0, 1.0), vec3<f32>(-1.0, -1.0, 1.0),
    );
    return corners[vertex_index];
}

@vertex
fn vs_decal(
    @builtin(vertex_index) vertex_index: u32,
    @location(0) pos_kind: vec4<f32>,
    @location(1) color_peak: vec4<f32>,
    @location(2) a: vec4<f32>,
    @location(3) b: vec4<f32>,
    @location(4) raised: f32,
) -> DecalOut {
    let light = PoolLight(pos_kind, color_peak, a, b);
    let corner = box_corner(vertex_index);
    let world = vec3<f32>(pos_kind.xy + corner.xy * pool_reach(light), b.z + corner.z * b.w);
    var out: DecalOut;
    out.clip = frame.view_proj * vec4<f32>(world, 1.0);
    out.pos_kind = pos_kind;
    out.color_peak = color_peak;
    out.a = a;
    out.b = b;
    out.raised = raised;
    return out;
}

// With raised roads in the scene: the same box, at least tall enough for the light
// on their walls to fade out inside it.
@vertex
fn vs_decal_decks(
    @builtin(vertex_index) vertex_index: u32,
    @location(0) pos_kind: vec4<f32>,
    @location(1) color_peak: vec4<f32>,
    @location(2) a: vec4<f32>,
    @location(3) b: vec4<f32>,
    @location(4) raised: f32,
) -> DecalOut {
    let half_height = max(b.w, wall_light_height(PoolLight(pos_kind, color_peak, a, b)));
    return place_box(vertex_index, pos_kind, color_peak, a, b, raised, half_height);
}

// While buildings catch light: also tall enough for a roof just under the light.
@vertex
fn vs_decal_buildings(
    @builtin(vertex_index) vertex_index: u32,
    @location(0) pos_kind: vec4<f32>,
    @location(1) color_peak: vec4<f32>,
    @location(2) a: vec4<f32>,
    @location(3) b: vec4<f32>,
    @location(4) raised: f32,
) -> DecalOut {
    let height = max(
        wall_light_height(PoolLight(pos_kind, color_peak, a, b)), pos_kind.z - b.z);
    return place_box(vertex_index, pos_kind, color_peak, a, b, raised, max(b.w, height));
}

// How far above its ground a light still reaches walls.
fn wall_light_height(light: PoolLight) -> f32 {
    return WALL_RISE_M + WALL_SLOPE * pool_reach(light);
}

fn place_box(
    vertex_index: u32, pos_kind: vec4<f32>, color_peak: vec4<f32>, a: vec4<f32>, b: vec4<f32>,
    raised: f32, half_height: f32,
) -> DecalOut {
    let reach = pool_reach(PoolLight(pos_kind, color_peak, a, b));
    let corner = box_corner(vertex_index);
    let world = vec3<f32>(pos_kind.xy + corner.xy * reach, b.z + corner.z * half_height);
    var out: DecalOut;
    out.clip = frame.view_proj * vec4<f32>(world, 1.0);
    out.pos_kind = pos_kind;
    out.color_peak = color_peak;
    out.a = a;
    out.b = b;
    out.raised = raised;
    return out;
}

// With a bridge over a road, both surfaces are inside a light's box, but the
// light belongs to the one it stands on. A raised light doesn't reach the ground.
// A raised surface takes light from what stands at its own height (b.z is the
// height under the light), allowing for its slope over the distance d; the limit
// there matches the box light_table gives a raised light. Both shares run from 0
// (ground) to 1 (a deck of its own), see scene/bridge_decks.get_raised_share.
fn surface_match(world: vec3<f32>, light: PoolLight, surface_raised: f32, light_raised: f32) -> f32 {
    let d = length(world.xy - light.pos_kind.xy);
    let level = 1.0 - smoothstep(1.5 + 0.1 * d, 2.5 + 0.15 * d, abs(world.z - light.b.z));
    return mix(1.0 - light_raised, level, surface_raised);
}

// Share of a pool caught by a deck wall. An approximation, not bounced light:
//  - From in front of the wall: brightest level with the ground at the light,
//    fading upward. Below that level the light's own deck is in the way if it is on one.
//  - From the wall's own road, on top: fading down from the edge. Only a raised
//    light level with this wall's top counts, so none comes through from behind.
// below_top is the distance down the wall; normal points away from the road.
fn wall_match(
    world: vec3<f32>, below_top: f32, normal: vec2<f32>, light: PoolLight, light_raised: f32,
) -> f32 {
    let wash = wall_wash(world, normal, light, light_raised);
    let top = vec3<f32>(world.xy, world.z + below_top);
    let spill = light_raised * surface_match(top, light, 1.0, light_raised)
        * (1.0 - smoothstep(0.0, WALL_SPILL_M, below_top));
    return WALL_LIGHT_SHARE * max(wash, spill);
}

// Share of a pool reaching a wall from in front of it, 0 to 1.
fn wall_wash(world: vec3<f32>, normal: vec2<f32>, light: PoolLight, light_raised: f32) -> f32 {
    let to_light = light.pos_kind.xy - world.xy;
    let distance = length(to_light);
    let slack = WALL_SLOPE * distance;
    // By angle, so a lamp on the road's edge doesn't switch on where the wall bends.
    let facing = smoothstep(0.0, 1.0, dot(normal, to_light) / max(distance, 1.0));
    let above = world.z - light.b.z;
    let rise = 1.0 - smoothstep(0.0, WALL_RISE_M, above - slack);
    let drop = 1.0 - smoothstep(0.0, mix(WALL_RISE_M, WALL_SPILL_M, light_raised), -above - slack);
    return facing * rise * drop;
}

// Pool light a building catches, before reflectance. Same math as
// rendering/building_light.py. Signs, storefronts and taillights (kind 2) light
// only the ground.
fn building_match(world: vec3<f32>, surface: f32, light: PoolLight, light_raised: f32) -> f32 {
    if (light.pos_kind.w == 2.0) {
        return 0.0;
    }
    if (surface == ROOF_SURFACE) {
        // Under a light, a roof catches the beam on its way to the ground: read
        // the pool where the ray through this point lands. A roof lower than the
        // ground at the light reads it straight, or the pool would outgrow its box.
        let clearance = light.pos_kind.z - world.z;
        if (clearance <= 0.0) {
            return 0.0;
        }
        let spread = max(1.0, (light.pos_kind.z - light.b.z) / clearance);
        let landing = light.pos_kind.xy + (world.xy - light.pos_kind.xy) * spread;
        // Like the ground, a roof far below a raised road gets none of its light.
        return pool_falloff(light, landing) * surface_match(world, light, light_raised, light_raised);
    }
    let angle = surface - WALL_SURFACE;
    let normal = vec2<f32>(cos(angle), sin(angle));
    var share = pool_falloff(light, world.xy) * wall_wash(world, normal, light, light_raised);
    if (light.pos_kind.w == 1.0) {
        // The pool holds the shallow angle its light meets the ground at. Past one
        // pole height (a.w) away, it meets a wall more squarely than that.
        let distance = length(light.pos_kind.xy - world.xy);
        share *= POLE_WALL_GAIN * max(1.0, distance / light.a.w);
    }
    return share;
}

// Without raised roads. Its own entry point because the extra branch below changes
// how the compiler rounds the falloff, which moves a few pixels of a flat scene.
@fragment
fn fs_decal(in: DecalOut) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(in.clip.xy);
    let depth = textureLoad(scene_depth, pixel, 0);
    if (depth <= SKY_DEPTH || textureLoad(scene_albedo, pixel, 0).a < 0.5) {
        discard;
    }
    let world = world_from_depth(in.clip.xy, depth);
    let light = PoolLight(in.pos_kind, in.color_peak, in.a, in.b);
    let value = in.color_peak.w * pool_falloff(light, world.xy);
    return vec4<f32>(in.color_peak.rgb * value, 1.0);
}

// With raised roads in the scene.
@fragment
fn fs_decal_decks(in: DecalOut) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(in.clip.xy);
    let depth = textureLoad(scene_depth, pixel, 0);
    let surface = textureLoad(scene_albedo, pixel, 0).a;
    if (depth <= SKY_DEPTH || abs(surface) < 0.5) {  // 0: buildings, deck undersides
        discard;
    }
    let world = world_from_depth(in.clip.xy, depth);
    let light = PoolLight(in.pos_kind, in.color_peak, in.a, in.b);
    let value = in.color_peak.w * road_light(world, surface, pixel, light, in.raised);
    return vec4<f32>(in.color_peak.rgb * value, 1.0);
}

// While buildings catch light (reflectance above 0), with or without raised roads.
@fragment
fn fs_decal_buildings(in: DecalOut) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(in.clip.xy);
    let depth = textureLoad(scene_depth, pixel, 0);
    let surface = textureLoad(scene_albedo, pixel, 0).a;
    if (depth <= SKY_DEPTH || abs(surface) < 0.5) {  // 0: deck undersides
        discard;
    }
    let world = world_from_depth(in.clip.xy, depth);
    let light = PoolLight(in.pos_kind, in.color_peak, in.a, in.b);
    var value = in.color_peak.w;
    if (surface >= ROOF_SURFACE) {
        value *= frame.grade2.y * building_match(world, surface, light, in.raised);
    } else {
        value *= road_light(world, surface, pixel, light, in.raised);
    }
    return vec4<f32>(in.color_peak.rgb * value, 1.0);
}

// Share of a pool reaching the ground or a raised road.
fn road_light(
    world: vec3<f32>, surface: f32, pixel: vec2<i32>, light: PoolLight, light_raised: f32,
) -> f32 {
    var value = pool_falloff(light, world.xy);
    if (surface < 0.0) {
        let angle = textureLoad(scene_windows, pixel, 0).a;
        value *= wall_match(
            world, -1.0 - surface, vec2<f32>(cos(angle), sin(angle)), light, light_raised);
    } else if (surface > 1.0 || light_raised > 0.0) {
        value *= surface_match(world, light, surface - 1.0, light_raised);
    }
    return value;
}
