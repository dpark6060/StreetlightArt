// Lamps in the water: each lamp near it draws a patch around its reflection, lit
// where the ripples have the slope that shows the lamp. Seen from low down that is a
// long streak. Thousands overlap, so they are drawn smaller than the picture, and
// city_water.wgsl enlarges them. Needs city_common.wgsl and city_waves.wgsl.

@group(0) @binding(1) var scene_depth: texture_depth_2d;
@group(3) @binding(3) var ripple_tex: texture_2d<f32>;  // from city_ripples.wgsl

struct StreakOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) lamp: vec3<f32>,
    @location(1) @interpolate(flat) light: vec3<f32>,
};

// The patch ends where slopes this many times the usual ones would be needed.
const PATCH_SLOPES: f32 = 2.0;
// Streaks dimmer than this, after exposure, aren't drawn.
const DIMMEST: f32 = 0.0008;
const SEARCH_STEPS: i32 = 14;

// Slope that shows a lamp at a point between camera and lamp. It rises from one to
// the other. ``heights``: of the camera (x) and the lamp (y) over the water.
fn get_needed_slope(along: f32, apart: f32, heights: vec2<f32>) -> f32 {
    return tan(0.5 * (atan2(heights.y, apart - along) - atan2(heights.x, along)));
}

// Where on the way from the camera to the lamp a slope is needed.
fn find_slope(slope: f32, apart: f32, heights: vec2<f32>) -> f32 {
    var low = 0.0;
    var high = apart;
    for (var i = 0; i < SEARCH_STEPS; i = i + 1) {
        let middle = 0.5 * (low + high);
        if (get_needed_slope(middle, apart, heights) < slope) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return 0.5 * (low + high);
}

// Half the width of the patch at a point on the way.
fn get_half_width(along: f32, apart: f32, heights: vec2<f32>, slope: f32) -> f32 {
    let to_camera = length(vec2<f32>(along, heights.x));
    let to_lamp = length(vec2<f32>(apart - along, heights.y));
    let up = heights.x / to_camera + heights.y / to_lamp;
    return slope * up / (1.0 / to_camera + 1.0 / to_lamp);
}

// How brightly water with ripples of this spread shows a lamp of light 1.
fn get_glint(world: vec3<f32>, lamp: vec3<f32>, ripples: Ripples) -> f32 {
    let to_camera = normalize(frame.camera.xyz - world);
    let apart = lamp - world;
    let half_way = normalize(normalize(apart) + to_camera);
    let missing = -half_way.xy / half_way.z - ripples.slope;
    let up = half_way.z * half_way.z;
    let share = exp(-dot(missing, missing) / ripples.spread) / (PI * ripples.spread * up * up);
    return get_fresnel(dot(half_way, to_camera)) * share
        / (4.0 * dot(apart, apart) * max(to_camera.z, 0.03));
}

// One light sprite of light_table.evaluate: its first and last vec4 say how high the
// water near it is (first.w).
@vertex
fn vs_streak(
    @builtin(vertex_index) vertex_index: u32,
    @location(0) place: vec4<f32>,
    @location(1) color_core: vec4<f32>,
    @location(2) params: vec4<f32>,
) -> StreakOut {
    var out: StreakOut;
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);  // off the screen
    let lamp = place.xyz;
    let camera = frame.camera.xyz;
    let heights = vec2<f32>(camera.z, lamp.z) - place.w;
    if (heights.x <= 0.1 || heights.y <= 0.1) {
        return out;
    }
    // All the light the lamp has in the picture, and what it would be a meter away.
    let pixels = PI * (color_core.w * color_core.w + 1.0 / 12.0);
    let away = length(lamp - camera) / frame.camera.w;
    out.lamp = lamp;
    out.light = color_core.rgb * params.x * pixels * away * away * water.gains.x * water.gains.z;

    let flat_way = lamp.xy - camera.xy;
    let apart = max(length(flat_way), 0.1);
    let ahead = flat_way / apart;
    // Both tiles at their roughest.
    let steep = water.waves.z * (1.0 + water.waves.w);
    let spread = 2.0 * steep * steep + LEAST_SPREAD;
    let slope = PATCH_SLOPES * sqrt(spread);
    let middle = find_slope(0.0, apart, heights);
    let calm = Ripples(vec2<f32>(0.0), 2.0 * water.waves.z * water.waves.z + LEAST_SPREAD);
    let peak = get_glint(vec3<f32>(camera.xy + ahead * middle, place.w), lamp, calm);
    let brightest = max(out.light.r, max(out.light.g, out.light.b)) * peak * frame.grade.x;
    if (brightest < DIMMEST) {
        return out;
    }
    let near = find_slope(-slope, apart, heights);
    let far = find_slope(slope, apart, heights);
    let half_width = max(
        max(get_half_width(near, apart, heights, slope), get_half_width(far, apart, heights, slope)),
        get_half_width(middle, apart, heights, slope));

    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
    );
    let corner = corners[vertex_index];
    let along = mix(near, far, corner.x);
    let texel_m = water.gains.w * length(vec2<f32>(along, heights.x)) / frame.camera.w;
    let side = vec2<f32>(-ahead.y, ahead.x) * corner.y * (half_width + texel_m);
    out.clip = frame.view_proj * vec4<f32>(camera.xy + ahead * along + side, place.w, 1.0);
    return out;
}

@fragment
fn fs_streak(in: StreakOut) -> @location(0) vec4<f32> {
    let texel = vec2<i32>(in.clip.xy);
    let ripples = textureLoad(ripple_tex, texel, 0);
    if (ripples.z == 0.0) {
        discard;
    }
    let pixel = get_texel_pixel(texel);
    let world = world_from_depth(
        vec2<f32>(pixel) + 0.5, textureLoad(scene_depth, pixel, 0));
    return vec4<f32>(in.light * get_glint(world, in.lamp, Ripples(ripples.xy, ripples.z)), 0.0);
}
