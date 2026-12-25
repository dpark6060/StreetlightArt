// The normal night look: horizon glow, lit air, and light on building edges and
// sides, all added to the scene's light. Plugs into city_composite.wgsl.

// Light on a wall that faces it, at full side shading.
const SIDE_LIGHT: f32 = 0.15;

fn horizon_glow(pixel: vec2<f32>) -> vec3<f32> {
    let fade = horizon_fade(pixel);
    if (fade <= 0.0) {
        return vec3<f32>(0.0);  // leaving this out changes how the sum below rounds
    }
    return frame.horizon_color.rgb * frame.atmos.w * fade;
}

fn airlight(surface: Surface) -> vec3<f32> {
    if (frame.atmos.y < 0.5) {
        return vec3<f32>(0.0);
    }
    var strength = 0.0;
    if (surface.depth > SKY_DEPTH) {
        let distance = length(world_from_depth(surface.pixel, surface.depth) - frame.camera.xyz);
        strength = 1.0 - exp(-distance / frame.atmos.x);
    } else {
        let dir = normalize(world_from_depth(surface.pixel, SKY_DEPTH) - frame.camera.xyz);
        let elevation = clamp(dir.z, 0.0, 1.0);
        strength = (1.0 - elevation) * (1.0 - elevation);
    }
    return frame.haze.rgb * frame.haze.w * strength;
}

fn relief_light(surface: Surface) -> vec3<f32> {
    // Squared: the eye sees small amounts of light on black as a lot.
    let outline = building_outline(surface);
    var share = outline * outline;
    if (is_wall(surface.kind)) {
        share += SIDE_LIGHT * frame.relief.z * (0.5 + 0.5 * wall_facing(surface.kind));
    }
    return frame.relief_color.rgb * share;
}

fn look_light(surface: Surface, light: vec3<f32>) -> vec3<f32> {
    let added = light
        + horizon_glow(surface.pixel)
        + airlight(surface)
        + relief_light(surface);
    return added * vignette(surface.pixel);
}

fn look_color(surface: Surface, mapped: vec3<f32>) -> vec3<f32> {
    return mapped;
}

// The horizon's glow and the lit air of the sky above.
fn look_sky(dir: vec3<f32>, blur: f32) -> vec3<f32> {
    let elevation = clamp(dir.z, 0.0, 1.0);
    let rise = elevation / max(length(dir.xy), 1e-3) * frame.camera.w;  // over the horizon (px)
    let glow = clamp(1.0 - rise / max(frame.atmos.z, 1.0), 0.0, 1.0);
    var light = frame.horizon_color.rgb * frame.atmos.w * glow * glow;
    if (frame.atmos.y >= 0.5) {
        light += frame.haze.rgb * frame.haze.w * (1.0 - elevation) * (1.0 - elevation);
    }
    return tonemap(light * frame.grade.x);
}

// This look's air adds light and hides nothing, and look_light already added it.
fn look_air(surface: Surface, sky: vec3<f32>) -> vec3<f32> {
    return sky;
}

fn look_veil(mapped: vec3<f32>) -> vec3<f32> {
    return mapped;
}
