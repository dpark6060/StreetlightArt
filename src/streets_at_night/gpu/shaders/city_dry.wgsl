// No water. Plugs into city_composite.wgsl in place of city_water.wgsl, so frames
// without it are compiled without a trace of it.

fn water_light(surface: Surface, light: vec3<f32>) -> vec3<f32> {
    return light;
}

fn water_sky(surface: Surface, color: vec3<f32>) -> vec3<f32> {
    return color;
}
