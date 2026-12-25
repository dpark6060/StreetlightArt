// Copies a drawn picture to the window, enlarged and sharpened if it is smaller
// (gpu/live_picture.py).

@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var between: sampler;
@group(0) @binding(2) var<uniform> sharpness: vec4<f32>;  // x = how much; 0 copies

struct Corner {
    @builtin(position) position: vec4<f32>,
    @location(0) place: vec2<f32>,
};

@vertex
fn vs_shown(@builtin(vertex_index) vertex_index: u32) -> Corner {
    let place = vec2<f32>(f32((vertex_index << 1u) & 2u), f32(vertex_index & 2u));
    return Corner(vec4<f32>(place.x * 2.0 - 1.0, 1.0 - place.y * 2.0, 0.0, 1.0), place);
}

// The picture's color at a place, spaced about as evenly as the eye sees it.
fn read_even(place: vec2<f32>) -> vec3<f32> {
    return sqrt(textureSampleLevel(picture, between, place, 0.0).rgb);
}

@fragment
fn fs_shown(corner: Corner) -> @location(0) vec4<f32> {
    let copied = textureSampleLevel(picture, between, corner.place, 0.0);
    if (sharpness.x <= 0.0) {
        return copied;
    }
    let texel = 1.0 / vec2<f32>(textureDimensions(picture));
    let west = read_even(corner.place - vec2<f32>(texel.x, 0.0));
    let east = read_even(corner.place + vec2<f32>(texel.x, 0.0));
    let north = read_even(corner.place - vec2<f32>(0.0, texel.y));
    let south = read_even(corner.place + vec2<f32>(0.0, texel.y));
    let center = sqrt(copied.rgb);
    let sharp = center + sharpness.x * (center - 0.25 * (west + east + north + south));
    // Never past what is around it, which would ring lamps with black.
    let low = min(center, min(min(west, east), min(north, south)));
    let high = max(center, max(max(west, east), max(north, south)));
    let color = clamp(sharp, low, high);
    return vec4<f32>(color * color, copied.a);
}
