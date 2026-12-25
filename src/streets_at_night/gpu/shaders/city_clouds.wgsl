// Draws the clouds. Needs city_common.wgsl and city_cloud_layer.wgsl.
//
// Each view ray takes a few steps through the slab, longer ones farther away.

@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(1) @binding(0) var<uniform> clouds: Clouds;
@group(1) @binding(1) var noise_tex: texture_2d<f32>;  // r = noise, g = its square, averaged with it
@group(1) @binding(2) var noise_sampler: sampler;
@group(1) @binding(3) var glow_tex: texture_2d<f32>;   // the city's light at the clouds' underside
@group(1) @binding(4) var glow_sampler: sampler;

@vertex
fn vs_clouds(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(positions[vertex_index], 0.0, 1.0);
}

@fragment
fn fs_clouds(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let depth = textureLoad(depth_tex, vec2<i32>(frag.xy), 0);
    let to_surface = world_from_depth(frag.xy, depth) - frame.camera.xyz;
    let distance = length(to_surface);
    var dir = to_surface / distance;
    if (abs(dir.z) < 1e-5) {
        dir.z = 1e-5;
    }
    // Where the ray is inside the slab.
    let bottom = (clouds.slab.x - frame.camera.z) / dir.z;
    let top = (clouds.slab.x + clouds.slab.y - frame.camera.z) / dir.z;
    let start = max(min(bottom, top), 0.0);
    let way = min(min(max(bottom, top), distance), clouds.slab.w) - start;
    if (way <= 0.0) {
        return vec4<f32>(0.0);
    }
    let steps = clouds.shape.w;
    let jitter = fract(52.9829189 * fract(dot(frag.xy, vec2<f32>(0.06711056, 0.00583715))));
    let flat_share = length(dir.xy);
    // The softness of the underside and the tops, so nothing cuts through a cloud in a line.
    let ramp = 0.3 * clouds.slab.y;
    var through = 1.0;
    var light = vec3<f32>(0.0);
    for (var i = 0.0; i < steps; i = i + 1.0) {
        let share = (i + jitter) / steps;
        let at = start + way * share * share;
        let step_m = way * (2.0 * i + 1.0) / (steps * steps);
        let place = frame.camera.xyz + dir * at;
        let height = place.z - clouds.slab.x;
        let footprint = max(step_m * flat_share, at / frame.camera.w);
        let thickness = cloud_thickness(place.xy, footprint);
        let solid = smoothstep(0.0, ramp, height) * smoothstep(0.0, ramp, thickness - height)
            * cloud_fade(at);
        if (solid <= 0.0) {
            continue;
        }
        let density = solid * clouds.slab.z;
        let passed = exp(-density * step_m);
        light += through * (1.0 - passed) * cloud_light(place, height, thickness, clouds.slab.z);
        through *= passed;
        if (through < 0.01) {
            through = 0.0;
            break;
        }
    }
    return vec4<f32>(light * clouds.tint.rgb, 1.0 - through);
}
