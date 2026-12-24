// Shared per-frame uniforms. Layout must match gpu_scene.pack_frame_uniforms.
struct Frame {
    view_proj: mat4x4<f32>,
    camera: vec4<f32>,    // xyz = camera position (m), w = focal length (px)
    viewport: vec4<f32>,  // x = width (px), y = height (px)
    knee: vec4<f32>,      // x = knee_start, y = knee_max, z = pool count, w = window extinction
    glow: vec4<f32>,      // x = steepness, y = wing exponent, z = tail strength, w = cutoff mult
    grade: vec4<f32>,     // x = 2^exposure, y = vignette strength, z = vignette radius, w = encode sRGB
    grade2: vec4<f32>,    // x = 1 for ACES, 0 for clip
};

@group(0) @binding(0) var<uniform> frame: Frame;

// Is a clip depth farther than the scene surface at its pixel? The tune scene's
// depth runs from 0 at the near plane to 1 at the far plane.
fn is_behind(depth: f32, scene_depth: f32) -> bool {
    return depth > scene_depth;
}

// How far the air shifts a light on screen: not at all this close up. The city
// renderer's is in city_haze.wgsl.
fn light_shimmer(ndc: vec2<f32>, distance: f32) -> vec2<f32> {
    return vec2<f32>(0.0);
}
