// No weather. Plugs into city_composite.wgsl in place of city_weather.wgsl, so
// frames without weather are compiled without a trace of it.

fn weather_surface(surface: Surface, albedo: vec3<f32>, pools: vec3<f32>) -> vec3<f32> {
    return albedo + pools;
}

fn weather_sky(water_at: vec3<f32>, dir: vec3<f32>, blur: f32) -> vec4<f32> {
    return vec4<f32>(0.0);
}

fn weather_veil(surface: Surface, seen: vec3<f32>, color: vec3<f32>) -> vec3<f32> {
    return color;
}
