// Per-frame uniforms for the city renderer. Members must match
// gpu/city_frame.FRAME_BLOCK (tests/test_uniform_block.py checks). Members shared with the tune scene's Frame
// (view_proj, camera, viewport, knee, glow, grade, grade2) keep the same names
// and meaning so sprites.wgsl and pool_falloff.wgsl work with either.
struct Frame {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera: vec4<f32>,          // xyz = camera position (m), w = focal length (px)
    viewport: vec4<f32>,        // x = width, y = height (px), z = horizon row (px), w = star gain
    knee: vec4<f32>,            // x = knee_start, y = knee_max
    glow: vec4<f32>,            // x = steepness, y = wing exponent, z = tail strength, w = cutoff mult
    grade: vec4<f32>,           // x = 2^exposure, y = vignette strength, z = vignette radius, w = encode sRGB
    grade2: vec4<f32>,          // x = 1 for ACES, 0 for clip, y = building reflectance (0-1),
                                // z = strength of windows' light on walls, w = its reach (m)
    haze: vec4<f32>,            // rgb = linear haze color, w = haze peak (0-1)
    atmos: vec4<f32>,           // x = extinction distance k (m), y = haze enabled, z = horizon half width (px), w = horizon peak
    horizon_color: vec4<f32>,   // rgb = linear horizon glow color
    win: vec4<f32>,             // x = window extinction strength, y = window max distance (m), zw = glow fade lo, hi (window px)
    dist: vec4<f32>,            // x = building max distance (m), y = window glow (m), z = 1 for high quality, w = max window glow (px)
    relief: vec4<f32>,          // x = outline strength, y = its width (px), z = side shading, w = angle its light comes from (rad)
    relief_color: vec4<f32>,    // rgb = linear color, w = 1 while buildings write their surface (below)
};

@group(0) @binding(0) var<uniform> frame: Frame;

// City depth is reversed: 1 at the near plane, 0 at the far plane, which is also
// what the depth buffer is cleared to. Float precision is finest near 0, so far
// surfaces stay apart even with a near plane of 1 m.
const SKY_DEPTH: f32 = 0.0;

// Albedo alpha of buildings while they catch light, have shaded sides or a vibe is
// on (else 0, never lit): a roof, or a wall plus the angle it faces, -pi to pi. Above every
// other surface: raised roads end at 2.
const ROOF_SURFACE: f32 = 3.0;
const WALL_SURFACE: f32 = 8.0;

// Albedo alpha of water that reflects. Under 0.5, so no pool lights it, and nothing
// takes it for ground.
const WATER_SURFACE: f32 = 0.25;

// Is a clip depth farther than the scene surface at its pixel?
fn is_behind(depth: f32, scene_depth: f32) -> bool {
    return depth < scene_depth;
}

// World position of a pixel from its (reversed) clip depth.
fn world_from_depth(pixel: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec2<f32>(
        pixel.x / frame.viewport.x * 2.0 - 1.0,
        1.0 - pixel.y / frame.viewport.y * 2.0,
    );
    let world = frame.inv_view_proj * vec4<f32>(ndc, depth, 1.0);
    return world.xyz / world.w;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}
