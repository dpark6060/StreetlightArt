// City post passes before the composite: window glow blur and stars.
// Needs city_common.wgsl.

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
    return vec4<f32>(in.color * frame.viewport.w, 1.0);
}

// The same behind clouds.
@group(1) @binding(0) var clouds_tex: texture_2d<f32>;

@fragment
fn fs_star_clouded(in: StarOut) -> @location(0) vec4<f32> {
    let clear = 1.0 - textureLoad(clouds_tex, vec2<i32>(in.clip.xy), 0).a;
    if (in.center_radius.z > 1.0) {
        let d = floor(in.clip.xy) - in.center_radius.xy;
        if (dot(d, d) > in.center_radius.z * in.center_radius.z) {
            discard;
        }
    }
    return vec4<f32>(in.color * frame.viewport.w * clear, 1.0);
}
