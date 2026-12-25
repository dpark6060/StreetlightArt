// How a lamp looks from the camera, and whether it or a pool is in view: gpu/light_table's
// math for the compute passes that write lights (city_cars.wgsl, city_fixed_lights.wgsl).
//
// Needs `cf`, a uniform with the members view_proj, planes, camera, view, air and sizes
// (see CarFrame), and `glow_match`.

// gpu/light_table.py _CORE_EDGE_PX2.
const CORE_EDGE_PX2: f32 = 1.0 / 12.0;
// glow_match covers glows from 2^LO px in steps of 1 / STEPS octaves.
const GLOW_MATCH_LO: f32 = -2.0;
const GLOW_MATCH_STEPS: f32 = 32.0;

struct Look {
    core_px: f32,
    core: f32,     // brightness of the core
    glow_px: f32,
    peak: f32,     // brightness of the glow's middle
};

fn is_in_view(center: vec3<f32>, radius: f32) -> bool {
    for (var i = 0; i < 5; i = i + 1) {
        if (dot(cf.planes[i].xyz, center) + cf.planes[i].w < -radius) {
            return false;
        }
    }
    return true;
}

// A lamp's core and glow, by its size and the brightness that reaches the camera.
fn get_look(size_m: f32, glow_m: f32, brightness: f32, distance: f32) -> Look {
    let to_px = cf.camera.w / distance;
    var look: Look;
    look.core_px = max(1.0, size_m * to_px * brightness);
    look.core = brightness;
    look.glow_px = glow_m * (1.0 + distance * cf.air.y) * to_px;
    look.glow_px = select(look.glow_px, 0.0, look.glow_px < cf.sizes.y);
    look.peak = cf.air.w * brightness;
    if (cf.sizes.w == 0.0) {
        return look;
    }
    let scale = cf.view.z;  // light_table._match_reference_frame
    let drawn = max(1.0, look.core_px * scale);
    look.core *= scale * scale
        * (look.core_px * look.core_px + CORE_EDGE_PX2) / (drawn * drawn + CORE_EDGE_PX2);
    look.core_px = drawn;
    if (look.glow_px > 0.0) {
        let place = clamp(
            (log2(look.glow_px) - GLOW_MATCH_LO) * GLOW_MATCH_STEPS, 0.0,
            f32(arrayLength(&glow_match)) - 1.001);
        let below = u32(place);
        look.peak *= scale * scale * mix(glow_match[below], glow_match[below + 1u], fract(place));
        look.glow_px *= scale;
    }
    return look;
}

// On screen, glow and shimmer included? sprites.wgsl sizes its quads the same way.
fn is_lamp_in_view(position: vec3<f32>, look: Look) -> bool {
    let clip = cf.view_proj * vec4<f32>(position, 1.0);
    if (clip.w <= 0.0) {
        return false;
    }
    let widest = floor(max(cf.view.x, cf.view.y) / 2.0);
    let extent = max(floor(look.core_px) + 2.0, min(floor(look.glow_px * cf.sizes.z) + 2.0, widest))
        + cf.view.w + 2.0;
    return all(abs(clip.xy / clip.w) <= vec2<f32>(1.0) + 2.0 * extent / cf.view.xy);
}
