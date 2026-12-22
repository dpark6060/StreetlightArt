// Per-frame uniforms for the city renderer. Layout must match
// gpu/city_frame.pack_city_frame. Members shared with the tune scene's Frame
// (view_proj, camera, viewport, knee, glow, grade, grade2) keep the same names
// and meaning so sprites.wgsl and pool_falloff.wgsl work with either.
struct Frame {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera: vec4<f32>,          // xyz = camera position (m), w = focal length (px)
    viewport: vec4<f32>,        // x = width, y = height (px), z = horizon row (px)
    knee: vec4<f32>,            // x = knee_start, y = knee_max
    glow: vec4<f32>,            // x = steepness, y = wing exponent, z = tail strength, w = cutoff mult
    grade: vec4<f32>,           // x = 2^exposure, y = vignette strength, z = vignette radius, w = encode sRGB
    grade2: vec4<f32>,          // x = 1 for ACES, 0 for clip
    haze: vec4<f32>,            // rgb = linear haze color, w = haze peak (0-1)
    atmos: vec4<f32>,           // x = extinction distance k (m), y = haze enabled, z = horizon half width (px), w = horizon peak
    horizon_color: vec4<f32>,   // rgb = linear horizon glow color
    win: vec4<f32>,             // x = window extinction strength, y = window max distance (m), zw = glow fade lo, hi (window px)
    dist: vec4<f32>,            // x = building max distance (m), y = window glow (m), z = 1 for high quality, w = max window glow (px)
};

@group(0) @binding(0) var<uniform> frame: Frame;

// World position of a pixel from its depth (WebGPU clip depth in [0, 1]).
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
