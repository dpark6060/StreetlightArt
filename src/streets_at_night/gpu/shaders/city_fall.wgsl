// Rain and snow: particles in a box around the camera. Needs city_common.wgsl.
//
// Nothing is simulated. A particle's place is worked out from its number and how
// far the rain or snow has moved, wrapped into the box, so it stands still in the
// world while the camera moves through it. Each one is hidden by
// whatever is nearer. In a looping video each one goes back by what it moved in a
// loop, once per loop, while it is faded out. Uniforms are packed by
// gpu/precipitation.py.

// Members must match gpu/precipitation.FALL_BLOCK (tests/test_uniform_block.py checks).
struct Fall {
    center: vec4<f32>,    // xyz = middle of the box (m), w = its side (m)
    place: vec4<f32>,     // xyz = where the middle is in the wrapped world, 0 to 1
    moved: vec4<f32>,     // xyz = how far an average particle has gone (m)
    velocity: vec4<f32>,  // xyz = of an average particle (m/s), w = shutter time (s)
    shape: vec4<f32>,     // x = width (m), y = flutter (m), z = seconds, w = spread of speeds
    unlit: vec4<f32>,     // rgb = linear light without the city's, w = height they start from (m)
    lit: vec4<f32>,       // rgb = tint of the city's light, w = how solid they are
    restart: vec4<f32>,   // xyz = how far an average particle goes in one loop (m),
                          // w = the loop's seconds; all 0 without a loop
    progress: vec4<f32>,  // x = share of the loop that has passed, y = share of it that
                          // a particle takes to fade out, and again to fade in
};

@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(1) @binding(0) var<uniform> fall: Fall;
@group(1) @binding(1) var pools_tex: texture_2d<f32>;
@group(1) @binding(2) var lights_tex: texture_2d<f32>;
@group(1) @binding(3) var windows_tex: texture_2d<f32>;
@group(1) @binding(4) var clouds_tex: texture_2d<f32>;

// Speeds are steps of this, so moved distances can wrap without a jump
// (WRAP_STEPS in gpu/precipitation.py).
const SPEED_STEPS: f32 = 64.0;
const LIGHT_TAPS: i32 = 8;

struct FallOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) across: vec2<f32>,  // -1 to 1 over the drawn quad
    @location(1) @interpolate(flat) light: vec4<f32>,
};

fn hidden() -> FallOut {
    var out: FallOut;
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    return out;
}

fn hash(seed: u32) -> u32 {
    let state = seed * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Four random numbers, 0 to 1, for a particle.
fn draws(index: u32) -> vec4<f32> {
    let a = hash(index);
    let b = hash(a);
    let c = hash(b);
    return vec4<f32>(vec4<u32>(a, b, c, hash(c)) >> vec4<u32>(8u)) / 16777216.0;
}

fn corner(vertex_index: u32) -> vec2<f32> {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    return corners[vertex_index];
}

// A particle's own speed over the average one's.
fn speed_ratio(draw: f32) -> f32 {
    return round((1.0 + fall.shape.w * (2.0 * draw - 1.0)) * SPEED_STEPS) / SPEED_STEPS;
}

// x = 1 once a particle has gone back in this loop, else 0; y = how much of it shows.
fn get_restart(index: u32) -> vec2<f32> {
    if (fall.restart.w == 0.0) {
        return vec2<f32>(0.0, 1.0);
    }
    let turn = fall.progress.x +f32(hash(index ^ 0x9e3779b9u) >> 8u) / 16777216.0;
    let from_restart = min(fract(turn), 1.0 - fract(turn));
    return vec2<f32>(floor(turn), smoothstep(0.0, fall.progress.y,from_restart));
}

fn particle_place(random: vec4<f32>, ratio: f32, restarts: f32) -> vec3<f32> {
    let moved = ratio * (fall.moved.xyz - restarts * fall.restart.xyz) / fall.center.w;
    return fall.center.xyz
        + (fract(random.xyz + moved - fall.place.xyz + 0.5) - 0.5) * fall.center.w;
}

// Gone at the box's edges, right at the lens, and above the clouds they fall from.
fn visibility(world: vec3<f32>) -> f32 {
    let from_middle = abs(world - fall.center.xyz) / (0.5 * fall.center.w);
    let edge = 1.0 - smoothstep(0.75, 1.0, max(from_middle.x, max(from_middle.y, from_middle.z)));
    let near = smoothstep(0.4, 1.5, length(world - frame.camera.xyz));
    return edge * near * (1.0 - smoothstep(fall.unlit.w, fall.unlit.w + 60.0, world.z));
}

fn to_pixel(clip: vec4<f32>) -> vec2<f32> {
    return vec2<f32>(clip.x / clip.w + 1.0, 1.0 - clip.y / clip.w) * 0.5 * frame.viewport.xy;
}

// The near plane can be farther away than the whole box: particles before it are
// drawn on it, in front of everything, instead of being cut off.
fn to_clip(pixel: vec2<f32>, depth: f32) -> vec4<f32> {
    let place = vec2<f32>(pixel.x / frame.viewport.x * 2.0 - 1.0, 1.0 - pixel.y / frame.viewport.y * 2.0);
    return vec4<f32>(place, min(depth, 1.0), 1.0);
}

// The scene's light around a pixel. A drop bends in light from a wide patch behind it.
fn light_around(pixel: vec2<f32>, turn: f32) -> vec3<f32> {
    let last = vec2<i32>(frame.viewport.xy) - vec2<i32>(1);
    var sum = vec3<f32>(0.0);
    for (var i = 0; i < LIGHT_TAPS; i = i + 1) {
        let angle = 6.2831853 * turn + 2.3999632 * f32(i);
        let reach = 0.06 * frame.viewport.y * sqrt((f32(i) + 0.5) / f32(LIGHT_TAPS));
        let tap = clamp(vec2<i32>(pixel + reach * vec2<f32>(cos(angle), sin(angle))), vec2<i32>(0), last);
        sum += min(textureLoad(pools_tex, tap, 0).rgb + textureLoad(lights_tex, tap, 0).rgb
            + textureLoad(windows_tex, tap, 0).rgb + textureLoad(clouds_tex, tap, 0).rgb, vec3<f32>(1.0));
    }
    return sum / f32(LIGHT_TAPS);
}

fn particle_light(pixel: vec2<f32>, turn: f32, solidity: f32) -> vec4<f32> {
    return vec4<f32>(fall.unlit.rgb + fall.lit.rgb * light_around(pixel, turn), solidity * fall.lit.w);
}

@vertex
fn vs_rain(@builtin(vertex_index) vertex_index: u32, @builtin(instance_index) index: u32) -> FallOut {
    let random = draws(index);
    let ratio = speed_ratio(random.w);
    let restart = get_restart(index);
    let head = particle_place(random, ratio, restart.x);
    let shown = visibility(head) * restart.y;
    let smear = ratio * fall.velocity.xyz * fall.velocity.w;
    let head_clip = frame.view_proj * vec4<f32>(head, 1.0);
    let tail_clip = frame.view_proj * vec4<f32>(head - smear, 1.0);
    if (shown <= 0.0 || head_clip.w < 0.3 || tail_clip.w < 0.3) {
        return hidden();
    }
    let head_px = to_pixel(head_clip);
    let tail_px = to_pixel(tail_clip);
    let along = head_px - tail_px;
    let length_px = max(length(along), 1.0);
    let direction = select(vec2<f32>(0.0, 1.0), along / length_px, length(along) > 0.01);
    let width_px = fall.shape.x * frame.camera.w / head_clip.w;
    // Never thinner than a pixel; thinner ones are fainter instead.
    let drawn_px = max(width_px, 1.0);
    let place = corner(vertex_index);
    let middle = 0.5 * (head_px + tail_px);
    let pixel = middle + direction * place.y * (0.5 * length_px + 0.5)
        + vec2<f32>(-direction.y, direction.x) * place.x * (0.5 * drawn_px + 0.5);
    var out: FallOut;
    out.clip = to_clip(pixel, head_clip.z / head_clip.w);
    out.across = place;
    out.light = particle_light(middle, random.x, shown * width_px / drawn_px);
    return out;
}

@vertex
fn vs_snow(@builtin(vertex_index) vertex_index: u32, @builtin(instance_index) index: u32) -> FallOut {
    let random = draws(index);
    let restart = get_restart(index);
    let place = particle_place(random, speed_ratio(random.w), restart.x);
    // Each flake swings at its own pace, 1.5 to 4 seconds a swing.
    let swung_s = fall.shape.z - restart.x * fall.restart.w;
    let swing = swung_s * mix(1.6, 4.2, random.w) + 6.2831853 * random.xy;
    let world = place + fall.shape.y * vec3<f32>(sin(swing.x), cos(swing.y), 0.0);
    let shown = visibility(place) * restart.y;
    let clip = frame.view_proj * vec4<f32>(world, 1.0);
    if (shown <= 0.0 || clip.w < 0.3) {
        return hidden();
    }
    let size_px = fall.shape.x * mix(0.5, 1.5, random.w) * frame.camera.w / clip.w;
    let drawn_px = max(size_px, 1.5);
    let share = size_px / drawn_px;
    let center = to_pixel(clip);
    let across = corner(vertex_index);
    var out: FallOut;
    out.clip = to_clip(center + across * (0.5 * drawn_px + 0.5), clip.z / clip.w);
    out.across = across;
    out.light = particle_light(center, random.x, shown * share * share);
    return out;
}

fn is_covered(clip: vec4<f32>) -> bool {
    return is_behind(clip.z, textureLoad(depth_tex, vec2<i32>(clip.xy), 0));
}

@fragment
fn fs_rain(in: FallOut) -> @location(0) vec4<f32> {
    if (is_covered(in.clip)) {
        discard;
    }
    let edge = (1.0 - in.across.x * in.across.x) * (1.0 - pow(abs(in.across.y), 4.0));
    let cover = clamp(in.light.a * edge, 0.0, 1.0);
    return vec4<f32>(in.light.rgb * cover, cover);
}

@fragment
fn fs_snow(in: FallOut) -> @location(0) vec4<f32> {
    if (is_covered(in.clip)) {
        discard;
    }
    let cover = clamp(in.light.a * (1.0 - smoothstep(0.3, 1.0, length(in.across))), 0.0, 1.0);
    return vec4<f32>(in.light.rgb * cover, cover);
}
