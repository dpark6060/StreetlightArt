// What water adds to the picture. Plugs into city_composite.wgsl; needs
// city_waves.wgsl and one of two files that define
//   read_mirror(pixel) -> the buildings' light in the water at a pixel, and in a the
//       share of its reflection that isn't sky:
// city_water_full.wgsl or city_water_fast.wgsl.

@group(3) @binding(3) var mirror_tex: texture_2d<f32>;  // buildings
@group(3) @binding(4) var streak_tex: texture_2d<f32>;  // lamps (city_streaks.wgsl)

// Directions the sky is looked up in, over the ripples a pixel can't show.
const SKY_SAMPLES: u32 = 16u;
// Clouds cost more to look up than the sky and are softer, so each quarter of the
// directions shares one look. pick_slope puts every fourth sample in the same quarter.
const CLOUD_SAMPLES: u32 = 4u;
const CLOUD_BLUR: f32 = 2.0;

// What this pixel mirrors; water_light reads it, water_sky uses it again.
var<private> mirrored: vec4<f32>;

// The lamps' streaks at a pixel, between the texels around it that are on water.
fn read_streaks(pixel: vec2<f32>) -> vec3<f32> {
    let place = get_texel_place(pixel);
    let last = vec2<i32>(textureDimensions(streak_tex)) - 1;
    var sum = vec3<f32>(0.0);
    var total = 1e-4;
    for (var i = 0; i < 4; i = i + 1) {
        let corner = vec2<f32>(f32(i & 1), f32(i >> 1u));
        let texel = clamp(vec2<i32>(floor(place) + corner), vec2<i32>(0), last);
        let near = 1.0 - abs(corner - fract(place));
        let is_water = textureLoad(albedo_tex, get_texel_pixel(texel), 0).a == WATER_SURFACE;
        let weight = select(0.0, near.x * near.y, is_water);
        sum += weight * textureLoad(streak_tex, texel, 0).rgb;
        total += weight;
    }
    return sum / total;
}

fn water_light(surface: Surface, light: vec3<f32>) -> vec3<f32> {
    if (surface.kind != WATER_SURFACE) {
        return light;
    }
    mirrored = read_mirror(surface.pixel);
    return light + mirrored.rgb + read_streaks(surface.pixel);
}

// The sky is laid on after the look, which paints it: a vibe has its own.
fn water_sky(surface: Surface, color: vec3<f32>) -> vec3<f32> {
    if (surface.kind != WATER_SURFACE) {
        return color;
    }
    let world = world_from_depth(surface.pixel, surface.depth);
    let to_camera = normalize(frame.camera.xyz - world);
    let ripples = read_ripples(world, 1.0);
    // Wide enough to hide that there are only a few samples.
    let blur = 0.8 * sqrt(ripples.spread);
    var veils: array<vec4<f32>, CLOUD_SAMPLES>;
    for (var i = 0u; i < CLOUD_SAMPLES; i = i + 1u) {
        // From the middle of the quarter's samples.
        let slope = pick_slope(ripples, SKY_SAMPLES / 2u + i, f32(SKY_SAMPLES));
        veils[i] = weather_sky(world, reflect_up(to_camera, get_normal(slope)), CLOUD_BLUR * blur);
    }
    var sky = vec3<f32>(0.0);
    var total = 0.0;
    for (var i = 0u; i < SKY_SAMPLES; i = i + 1u) {
        let normal = get_normal(pick_slope(ripples, i, f32(SKY_SAMPLES)));
        let share = get_fresnel(dot(normal, to_camera));
        let veil = veils[i % CLOUD_SAMPLES];
        sky += share * mix(look_sky(reflect_up(to_camera, normal), blur), veil.rgb, veil.a);
        total += share;
    }
    sky = look_air(surface, sky / total) * vignette(surface.pixel);
    let share = min(water.gains.x * total / f32(SKY_SAMPLES), 1.0)
        * (1.0 - mirrored.a);
    return mix(color, max(color, sky), share);
}
