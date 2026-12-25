// For each texel of the ripples' texture, the row of the nearest texel at or above it
// that isn't water, or -1: where city_mirror_flipped.wgsl starts looking for buildings.

@group(0) @binding(0) var ripple_tex: texture_2d<f32>;  // z = 0 where there is no water
@group(0) @binding(1) var shore_rows: texture_storage_2d<r32sint, write>;

@compute @workgroup_size(16)
fn find_shore_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(textureDimensions(ripple_tex));
    let column = i32(id.x);
    if (column >= size.x) {
        return;
    }
    var shore = -1;
    for (var row = 0; row < size.y; row = row + 1) {
        let texel = vec2<i32>(column, row);
        if (textureLoad(ripple_tex, texel, 0).z == 0.0) {
            shore = row;
        }
        textureStore(shore_rows, texel, vec4<i32>(shore, 0, 0, 0));
    }
}
