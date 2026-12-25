// The windows of a wall: their grid, and which are lit, how brightly and in what
// color. Shared by the wall shader and the pass that works out their glow. Needs
// city_common.wgsl.
//
// Everything shared by a building or a floor comes from the window table
// (rendering/window_table.py, packed by gpu/window_buffers.py). The per-window
// draws use the same hash as rendering/window_hash.py, so the CPU pass draws the
// same windows.

struct Wall {
    color_len: vec4<f32>,   // rgb = shaded linear wall color, w = wall length (m)
    info: vec4<f32>,        // x = building index (u32 bits), y = edge index, z = angle it faces (rad)
    centroid: vec4<f32>,    // xy = building centroid, z = base height (m)
};

// Layout must match gpu/window_buffers.pack_window_table.
struct WindowBuilding {
    a: vec4<f32>,   // x = floor height, y = row base, z = rows, w = pitch (m)
    b: vec4<f32>,   // x = window width, y = window height, z = side margin (m), w = Kelvin jitter
    c: vec4<f32>,   // x = brightness lo, y = brightness hi, z = saturation, w = lit fraction
    d: vec4<f32>,   // x = mean Kelvin, y = first floor (u32 bits), z = seed (u32 bits)
};

@group(0) @binding(1) var<storage, read> walls: array<Wall>;
@group(0) @binding(2) var<storage, read> window_buildings: array<WindowBuilding>;
@group(0) @binding(3) var<storage, read> window_floors: array<vec2<f32>>;  // x = Kelvin, y = lit probability

// --- hashing -----------------------------------------------------------

fn pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(a: u32, b: u32, c: u32, d: u32, salt: u32) -> f32 {
    let h = pcg(a ^ pcg(b ^ pcg(c ^ pcg(d ^ pcg(salt)))));
    return f32(h) / 4294967295.0;
}

// --- Kelvin -> sRGB (port of utils.colors.kelvin_to_rgb) ----------------

fn kelvin_to_srgb(kelvin: f32, saturation: f32) -> vec3<f32> {
    let temp = clamp(kelvin, 1000.0, 40000.0) / 100.0;
    var red = 255.0;
    var green = 0.0;
    var blue = 255.0;
    if (temp <= 66.0) {
        green = 99.4708025861 * log(temp) - 161.1195681661;
    } else {
        red = 329.698727446 * pow(temp - 60.0, -0.1332047592);
        green = 288.1221695283 * pow(temp - 60.0, -0.0755148492);
    }
    if (temp < 66.0) {
        if (temp <= 19.0) {
            blue = 0.0;
        } else {
            blue = 138.5177312231 * log(temp - 10.0) - 305.0447927307;
        }
    }
    let rgb = clamp(vec3<f32>(red, green, blue), vec3<f32>(0.0), vec3<f32>(255.0));
    let gray = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let adjusted = clamp(vec3<f32>(gray) + saturation * (rgb - vec3<f32>(gray)), vec3<f32>(0.0), vec3<f32>(255.0));
    return adjusted / 255.0;
}

// --- window grid ---------------------------------------------------------

// One wall's window grid: rows and sizes from the building's table entry,
// columns from this wall's length.
struct Grid {
    rows: f32,
    cols: f32,
    row_base: f32,   // z of the bottom of row 0's floor band (m)
    col_base: f32,   // wall_u of the left of column 0's pitch band (m)
    floor_h: f32,
    pitch: f32,
    win_w: f32,
    win_h: f32,
};

// Same column rule as rendering/window_table.get_wall_columns.
fn window_grid(wall: Wall, bld: WindowBuilding) -> Grid {
    let pitch = bld.a.w;
    let side = bld.b.z;
    let usable_w = wall.color_len.w - 2.0 * side;
    var cols = 0.0;
    if (usable_w > 0.0) {
        cols = floor(usable_w / pitch);
    }
    let col_base = side + (usable_w - cols * pitch) / 2.0;
    return Grid(bld.a.z, cols, bld.a.y, col_base, bld.a.x, pitch, bld.b.x, bld.b.y);
}

// Linear emission of one window cell, or zero if it is unlit. Same draws as
// rendering/window_table.get_window_draws.
fn cell_emission(wall: Wall, bld: WindowBuilding, row: f32, col: f32) -> vec3<f32> {
    let seed = bitcast<u32>(bld.d.z);
    let edge = u32(wall.info.y);
    let r = u32(row);
    let c = u32(col);
    let floor_values = window_floors[bitcast<u32>(bld.d.y) + r];
    if (rand01(seed, edge, r, c, 1u) >= floor_values.y) {
        return vec3<f32>(0.0);
    }
    let kelvin = floor_values.x + bld.b.w * (2.0 * rand01(seed, edge, r, c, 2u) - 1.0);
    let lo = bld.c.x;
    let brightness = lo + rand01(seed, edge, r, c, 3u) * (bld.c.y - lo);
    return srgb_to_linear(kelvin_to_srgb(kelvin, bld.c.z)) * brightness;
}

// Share of the grid's area that is window.
fn window_share(grid: Grid) -> f32 {
    return (grid.win_w * grid.win_h) / (grid.pitch * grid.floor_h);
}

// --- stored light --------------------------------------------------------

// Linear light in 32 bits: 9 for each color and a shared 5 bit exponent.
fn pack_light(light: vec3<f32>) -> u32 {
    let peak = max(light.r, max(light.g, light.b));
    if (peak < 1e-6) {
        return 0u;
    }
    let exponent = clamp(floor(log2(peak)) + 1.0, -15.0, 16.0);
    let parts = vec3<u32>(min(round(light * exp2(9.0 - exponent)), vec3<f32>(511.0)));
    return parts.r | (parts.g << 9u) | (parts.b << 18u) | (u32(exponent + 15.0) << 27u);
}

fn unpack_light(packed: u32) -> vec3<f32> {
    let parts = vec3<u32>(packed, packed >> 9u, packed >> 18u) & vec3<u32>(511u);
    return vec3<f32>(parts) * exp2(f32(packed >> 27u) - 24.0);
}
