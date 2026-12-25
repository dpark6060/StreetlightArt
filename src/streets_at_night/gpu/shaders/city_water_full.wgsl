// Reads what city_mirror.wgsl drew. Plugs into city_water.wgsl.

// Average over the water around a pixel: light, and the share of the reflection that
// isn't sky. The weights are those of a 4 by 4 block averaged twice, so every ray
// city_mirror.wgsl shares out over a block counts the same, without showing blocks.
fn read_mirror(pixel: vec2<f32>) -> vec4<f32> {
    let last = vec2<i32>(frame.viewport.xy) - vec2<i32>(1);
    var sum = vec4<f32>(0.0);
    var total = 0.0;
    for (var y = -3; y <= 3; y = y + 1) {
        for (var x = -3; x <= 3; x = x + 1) {
            let at = clamp(vec2<i32>(pixel) + vec2<i32>(x, y), vec2<i32>(0), last);
            let found = textureLoad(mirror_tex, at, 0);
            let weight = f32((4 - abs(x)) * (4 - abs(y))) * step(1.0, found.a);
            sum += weight * vec4<f32>(found.rgb, found.a - 1.0);
            total += weight;
        }
    }
    return sum / max(total, 1.0);
}
