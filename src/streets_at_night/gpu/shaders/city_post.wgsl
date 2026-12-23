// City post passes: window glow blur, stars, and the final composite.
// Needs city_common.wgsl and pool_falloff.wgsl (soft_knee).

@vertex
fn vs_fullscreen(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(positions[vertex_index], 0.0, 1.0);
}

// --- window glow: separable box blur (port of building_pass._apply_window_glow)
//
// Each source pixel carries its own radius in alpha (its building's glow,
// which shrinks with distance), so this gathers as a scatter would: a source
// pixel q reaches p when |p - q| <= r_q, with weight 1 / (2 r_q + 1). The x
// pass passes on a luminance-weighted radius for the y pass. frame.dist.w is
// the largest radius in the frame.

@group(0) @binding(1) var blur_src: texture_2d<f32>;

fn box_blur(pixel: vec2<i32>, axis: vec2<i32>) -> vec4<f32> {
    let reach = i32(frame.dist.w);
    if (reach <= 0) {
        return textureLoad(blur_src, pixel, 0);
    }
    let size = vec2<i32>(frame.viewport.xy);
    var sum = vec3<f32>(0.0);
    var radius_sum = 0.0;
    var weight_sum = 0.0;
    for (var i = -reach; i <= reach; i = i + 1) {
        let p = clamp(pixel + axis * i, vec2<i32>(0), size - vec2<i32>(1));
        let src = textureLoad(blur_src, p, 0);
        if (f32(abs(i)) <= src.a) {
            let contribution = src.rgb / (2.0 * src.a + 1.0);
            let luminance = contribution.r + contribution.g + contribution.b;
            sum += contribution;
            radius_sum += src.a * luminance;
            weight_sum += luminance;
        }
    }
    let radius = select(0.0, round(radius_sum / weight_sum), weight_sum > 0.0);
    return vec4<f32>(sum, radius);
}

@fragment
fn fs_blur_x(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    return box_blur(vec2<i32>(frag.xy), vec2<i32>(1, 0));
}

@fragment
fn fs_blur_y(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    return box_blur(vec2<i32>(frag.xy), vec2<i32>(0, 1));
}

// --- stars (port of compositor._add_stars; positions drawn on the CPU) ----

struct StarOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) center_radius: vec3<f32>,
    @location(1) color: vec3<f32>,
};

@vertex
fn vs_star(
    @builtin(vertex_index) vertex_index: u32,
    @location(0) xy_radius: vec3<f32>,   // pixel x, pixel y, radius (px)
    @location(1) color: vec3<f32>,
) -> StarOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
    );
    let r = select(floor(xy_radius.z), 0.0, xy_radius.z <= 1.0);
    let lo = xy_radius.xy - vec2<f32>(r);
    let hi = xy_radius.xy + vec2<f32>(r + 1.0);
    let pixel = mix(lo, hi, corners[vertex_index]);
    var out: StarOut;
    out.clip = vec4<f32>(
        pixel.x / frame.viewport.x * 2.0 - 1.0, 1.0 - pixel.y / frame.viewport.y * 2.0, 0.0, 1.0,
    );
    out.center_radius = xy_radius;
    out.color = color;
    return out;
}

@fragment
fn fs_star(in: StarOut) -> @location(0) vec4<f32> {
    if (in.center_radius.z > 1.0) {
        let d = floor(in.clip.xy) - in.center_radius.xy;
        if (dot(d, d) > in.center_radius.z * in.center_radius.z) {
            discard;
        }
    }
    return vec4<f32>(in.color, 1.0);
}

// --- composite ---------------------------------------------------------

@group(0) @binding(1) var albedo_tex: texture_2d<f32>;
@group(0) @binding(2) var pools_tex: texture_2d<f32>;
@group(0) @binding(3) var windows_tex: texture_2d<f32>;
@group(0) @binding(4) var lights_tex: texture_2d<f32>;
@group(0) @binding(5) var depth_tex: texture_depth_2d;

fn horizon_glow(row: f32) -> vec3<f32> {
    let half_width = frame.atmos.z;
    if (half_width <= 0.0) {
        return vec3<f32>(0.0);
    }
    let offset = abs(row - frame.viewport.z);
    if (offset >= half_width) {
        return vec3<f32>(0.0);
    }
    let fade = (1.0 - offset / half_width) * (1.0 - offset / half_width);
    return frame.horizon_color.rgb * frame.atmos.w * fade;
}

fn airlight(pixel_center: vec2<f32>, depth: f32) -> vec3<f32> {
    if (frame.atmos.y < 0.5) {
        return vec3<f32>(0.0);
    }
    var strength = 0.0;
    if (depth > SKY_DEPTH) {
        let distance = length(world_from_depth(pixel_center, depth) - frame.camera.xyz);
        strength = 1.0 - exp(-distance / frame.atmos.x);
    } else {
        let dir = normalize(world_from_depth(pixel_center, SKY_DEPTH) - frame.camera.xyz);
        let elevation = clamp(dir.z, 0.0, 1.0);
        strength = (1.0 - elevation) * (1.0 - elevation);
    }
    return frame.haze.rgb * frame.haze.w * strength;
}

fn vignette(pixel: vec2<f32>) -> f32 {
    let center = frame.viewport.xy / 2.0;
    let half_diag = length(center);
    let inner = frame.grade.z * half_diag;
    let fade_range = max(half_diag - inner, 1.0);
    let t = clamp((length(pixel - center) - inner) / fade_range, 0.0, 1.0);
    return 1.0 - frame.grade.y * t;
}

fn tonemap_aces(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb(linear: vec3<f32>) -> vec3<f32> {
    let lin = clamp(linear, vec3<f32>(0.0), vec3<f32>(1.0));
    let high = 1.055 * pow(lin, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(high, lin * 12.92, lin <= vec3<f32>(0.0031308));
}

@fragment
fn fs_composite(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(frag.xy);
    let row_col = floor(frag.xy);
    let depth = textureLoad(depth_tex, pixel, 0);
    var linear = textureLoad(albedo_tex, pixel, 0).rgb
        + soft_knee(textureLoad(pools_tex, pixel, 0).rgb, frame.knee.x, frame.knee.y)
        + textureLoad(windows_tex, pixel, 0).rgb
        + textureLoad(lights_tex, pixel, 0).rgb
        + horizon_glow(row_col.y)
        + airlight(frag.xy, depth);
    linear = linear * vignette(row_col) * frame.grade.x;
    var mapped = clamp(linear, vec3<f32>(0.0), vec3<f32>(1.0));
    if (frame.grade2.x > 0.5) {
        mapped = tonemap_aces(linear);
    }
    if (frame.grade.w > 0.5) {
        mapped = linear_to_srgb(mapped);
    }
    return vec4<f32>(mapped, 1.0);
}
