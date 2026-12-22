// Tune-scene ground pools: every pool evaluated per ground pixel from a
// storage buffer (the scene has < 64 lights). Needs pool_falloff.wgsl.

@group(0) @binding(1) var<storage, read> pools: array<PoolLight>;

fn ground_illumination(ground: vec2<f32>) -> vec3<f32> {
    var total = vec3<f32>(0.0);
    let count = u32(frame.knee.z);
    for (var i = 0u; i < count; i = i + 1u) {
        let light = pools[i];
        total += light.color_peak.rgb * (light.color_peak.w * pool_falloff(light, ground));
    }
    return soft_knee(total, frame.knee.x, frame.knee.y);
}
