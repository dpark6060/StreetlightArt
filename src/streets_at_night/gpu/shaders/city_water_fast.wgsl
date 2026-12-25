// Reads what city_mirror_fast.wgsl drew. Plugs into city_water.wgsl.

// Between the texels around a pixel: light, and the share of the reflection that isn't
// sky. Each of the four corners is the average of a 2 by 2 block, over which
// city_mirror_fast.wgsl shares out its rays. Texels without water don't count.
fn read_mirror(pixel: vec2<f32>) -> vec4<f32> {
    let place = get_texel_place(pixel) - 0.5;
    let first = floor(place);
    let part = place - first;
    let last = vec2<i32>(textureDimensions(mirror_tex)) - 1;
    var sum = vec4<f32>(0.0);
    var total = 1e-4;
    for (var y = 0; y < 3; y = y + 1) {
        for (var x = 0; x < 3; x = x + 1) {
            let texel = clamp(vec2<i32>(first) + vec2<i32>(x, y), vec2<i32>(0), last);
            let found = textureLoad(mirror_tex, texel, 0);
            let across = vec3<f32>(1.0 - part.x, 1.0, part.x);
            let down = vec3<f32>(1.0 - part.y, 1.0, part.y);
            let weight = across[x] * down[y] * step(1.0, found.a);
            sum += weight * vec4<f32>(found.rgb, found.a - 1.0);
            total += weight;
        }
    }
    return sum / total;
}
