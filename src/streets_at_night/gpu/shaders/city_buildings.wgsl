// Building walls with procedural lit windows. Needs city_common.wgsl and
// city_windows.wgsl. This shader draws the windows that one pixel sees, and the
// glow they cast on the wall, which city_window_glow.wgsl worked out before.

@group(0) @binding(4) var<storage, read> glow_first_cells: array<u32>;  // by wall
@group(0) @binding(5) var<storage, read> glow_cells: array<u32>;        // pack_light

struct WallOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) wall_u: f32,
    @location(2) @interpolate(flat) wall_id: u32,
};

struct SurfaceTargets {
    @location(0) albedo: vec4<f32>,
    @location(1) window: vec4<f32>,
};

fn too_far(centroid: vec2<f32>) -> bool {
    return length(centroid - frame.camera.xy) > frame.dist.x;
}

@vertex
fn vs_wall(
    @location(0) position: vec3<f32>,
    @location(1) wall_u: f32,
    @location(2) wall_id: u32,
) -> WallOut {
    var out: WallOut;
    if (too_far(walls[wall_id].centroid.xy)) {
        out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    out.clip = frame.view_proj * vec4<f32>(position, 1.0);
    out.world = position;
    out.wall_u = wall_u;
    out.wall_id = wall_id;
    return out;
}

// --- window grid ---------------------------------------------------------

// Same cutoff as rendering/light_pass.MIN_GLOW_RADIUS_PX.
const MIN_GLOW_RADIUS_PX: f32 = 2.0;

// High quality integrates every window cell under the pixel footprint; past
// this many cells per axis it uses the expected (average) emission instead.
const MAX_FOOTPRINT_CELLS: f32 = 16.0;

// Low quality: is the pixel center inside a window? Aliases once windows
// get near pixel size.
fn point_emission(wall: Wall, bld: WindowBuilding, grid: Grid, wall_u: f32, z: f32) -> vec3<f32> {
    let row = floor((z - grid.row_base) / grid.floor_h);
    let col = floor((wall_u - grid.col_base) / grid.pitch);
    if (row < 0.0 || row >= grid.rows || col < 0.0 || col >= grid.cols) {
        return vec3<f32>(0.0);
    }
    let row_center = grid.row_base + grid.floor_h * (row + 0.5);
    let col_center = grid.col_base + grid.pitch * (col + 0.5);
    if (abs(z - row_center) > grid.win_h * 0.5 || abs(wall_u - col_center) > grid.win_w * 0.5) {
        return vec3<f32>(0.0);
    }
    return cell_emission(wall, bld, row, col);
}

// Overlap length of [a0, a1] and [b0, b1].
fn overlap(a0: f32, a1: f32, b0: f32, b1: f32) -> f32 {
    return max(0.0, min(a1, b1) - max(a0, b0));
}

// High quality: the pixel's footprint on the wall, as a (u, z) box of half
// extents `half`, box-filters every window cell it touches. Each window
// adds light in proportion to the area it covers, so sub-pixel windows add
// their share of a pixel instead of all or nothing (matches the CPU's
// area-weighted sub-pixel path).
fn area_emission(
    wall: Wall, bld: WindowBuilding, grid: Grid, wall_u: f32, z: f32, half: vec2<f32>,
) -> vec3<f32> {
    let floor_h = grid.floor_h;
    let pitch = grid.pitch;
    let win_w = grid.win_w;
    let win_h = grid.win_h;
    let u0 = wall_u - half.x;
    let u1 = wall_u + half.x;
    let z0 = z - half.y;
    let z1 = z + half.y;
    let footprint_area = 4.0 * half.x * half.y;

    let col_lo = max(floor((u0 - grid.col_base) / pitch), 0.0);
    let col_hi = min(floor((u1 - grid.col_base) / pitch), grid.cols - 1.0);
    let row_lo = max(floor((z0 - grid.row_base) / floor_h), 0.0);
    let row_hi = min(floor((z1 - grid.row_base) / floor_h), grid.rows - 1.0);
    if (col_lo > col_hi || row_lo > row_hi) {
        return vec3<f32>(0.0);
    }

    if (col_hi - col_lo >= MAX_FOOTPRINT_CELLS || row_hi - row_lo >= MAX_FOOTPRINT_CELLS) {
        // Too many cells to loop: the expected emission of a window, times
        // the share of the footprint the window grid covers.
        let grid_u = overlap(u0, u1, grid.col_base, grid.col_base + grid.cols * pitch);
        let grid_z = overlap(z0, z1, grid.row_base, grid.row_base + grid.rows * floor_h);
        let window_share = (win_w * win_h) / (pitch * floor_h);
        let brightness = 0.5 * (bld.c.x + bld.c.y);
        let mean = srgb_to_linear(kelvin_to_srgb(bld.d.x, bld.c.z)) * brightness;
        return mean * bld.c.w * window_share * grid_u * grid_z / footprint_area;
    }

    var sum = vec3<f32>(0.0);
    for (var row = row_lo; row <= row_hi; row = row + 1.0) {
        let row_center = grid.row_base + floor_h * (row + 0.5);
        let cover_z = overlap(z0, z1, row_center - win_h * 0.5, row_center + win_h * 0.5);
        if (cover_z <= 0.0) {
            continue;
        }
        for (var col = col_lo; col <= col_hi; col = col + 1.0) {
            let col_center = grid.col_base + pitch * (col + 0.5);
            let cover_u = overlap(u0, u1, col_center - win_w * 0.5, col_center + win_w * 0.5);
            if (cover_u > 0.0) {
                sum += cell_emission(wall, bld, row, col) * (cover_u * cover_z);
            }
        }
    }
    return sum / footprint_area;
}

fn window_emission(
    wall: Wall, bld: WindowBuilding, wall_u: f32, z: f32, distance: f32, half: vec2<f32>,
) -> vec3<f32> {
    if (distance > frame.win.y) {
        return vec3<f32>(0.0);
    }
    let grid = window_grid(wall, bld);
    if (grid.rows < 1.0 || grid.cols < 1.0) {
        return vec3<f32>(0.0);
    }
    var emission: vec3<f32>;
    if (frame.dist.z > 0.5) {
        emission = area_emission(wall, bld, grid, wall_u, z, half);
    } else {
        emission = point_emission(wall, bld, grid, wall_u, z);
    }
    let k = frame.atmos.x;
    var extinction = 1.0;
    if (frame.win.x != 0.0 && k > 0.0) {
        extinction = exp(-distance * frame.win.x / k);
    }
    return emission * extinction;
}

// Share of the glow kept for windows this tall on screen, same rule as
// building_pass.get_window_glow_fade: full up to win.z px, none from win.w.
fn window_glow_fade(window_px: f32) -> f32 {
    if (window_px >= frame.win.w) {
        return 0.0;
    }
    if (window_px <= frame.win.z) {
        return 1.0;
    }
    return (frame.win.w - window_px) / (frame.win.w - frame.win.z);
}

// This building's window glow radius in pixels (0 = none), same rule as
// building_pass.get_window_glow_px. Rounded like the CPU's box kernel. Faded
// by window height, which doesn't foreshorten when the wall turns away.
fn window_glow_px(bld: WindowBuilding, distance: f32) -> f32 {
    if (frame.dist.y <= 0.0 || distance <= 0.0) {
        return 0.0;
    }
    let px_per_m = frame.camera.w / distance;
    let glow = frame.dist.y * px_per_m * window_glow_fade(bld.b.y * px_per_m);
    if (glow < MIN_GLOW_RADIUS_PX) {
        return 0.0;
    }
    return min(round(glow), frame.dist.w);
}

// A stored cell of a wall's glow.
fn load_glow(first: u32, grid: Grid, col: f32, row: f32) -> vec3<f32> {
    return unpack_light(glow_cells[first + u32(row * grid.cols + col)]);
}

// Light the windows cast on the wall at (wall_u, z), blended between the stored
// cells. Pixels much bigger than its reach take the building's average instead,
// or far walls would flicker.
fn wall_glow(
    wall_id: u32, wall: Wall, bld: WindowBuilding, wall_u: f32, z: f32, distance: f32,
    half: vec2<f32>,
) -> vec3<f32> {
    let grid = window_grid(wall, bld);
    if (distance > frame.win.y || grid.rows < 1.0 || grid.cols < 1.0) {
        return vec3<f32>(0.0);
    }
    let last = vec2<f32>(grid.cols, grid.rows) - 1.0;
    let place = clamp(
        vec2<f32>((wall_u - grid.col_base) / grid.pitch, (z - grid.row_base) / grid.floor_h) - 0.5,
        vec2<f32>(0.0), last);
    let low = floor(place);
    let high = min(low + 1.0, last);
    let part = place - low;
    let first = glow_first_cells[wall_id];
    let near = mix(
        mix(load_glow(first, grid, low.x, low.y), load_glow(first, grid, high.x, low.y), part.x),
        mix(load_glow(first, grid, low.x, high.y), load_glow(first, grid, high.x, high.y), part.x),
        part.y);
    let average = srgb_to_linear(kelvin_to_srgb(bld.d.x, bld.c.z))
        * (0.5 * (bld.c.x + bld.c.y) * bld.c.w * window_share(grid));
    let reach = frame.grade2.w;
    let glow = mix(near, average, smoothstep(reach, 4.0 * reach, 2.0 * max(half.x, half.y)));
    var extinction = 1.0;
    if (frame.win.x != 0.0 && frame.atmos.x > 0.0) {
        extinction = exp(-distance * frame.win.x / frame.atmos.x);
    }
    return glow * (frame.grade2.z * extinction);
}

@fragment
fn fs_wall(in: WallOut) -> SurfaceTargets {
    // Pixel footprint on the wall, taken before any non-uniform branch.
    let du = vec2<f32>(dpdx(in.wall_u), dpdy(in.wall_u));
    let dz = vec2<f32>(dpdx(in.world.z), dpdy(in.world.z));
    let half = max(0.5 * vec2<f32>(abs(du.x) + abs(du.y), abs(dz.x) + abs(dz.y)), vec2<f32>(1e-6));

    let wall = walls[in.wall_id];
    let bld = window_buildings[bitcast<u32>(wall.info.x)];
    let distance = length(frame.camera.xyz - wall.centroid.xyz);
    var out: SurfaceTargets;
    // Albedo alpha: the angle the wall faces while something reads it, else 0, never lit.
    out.albedo = vec4<f32>(
        wall.color_len.rgb, select(0.0, WALL_SURFACE + wall.info.z, frame.relief_color.w > 0.0));
    if (frame.grade2.z > 0.0) {
        out.albedo += vec4<f32>(wall_glow(
            in.wall_id, wall, bld, in.wall_u, in.world.z - wall.centroid.z, distance, half), 0.0);
    }
    // Alpha carries the glow radius to the blur passes. Windows are laid out
    // by height above the building's base.
    out.window = vec4<f32>(
        window_emission(wall, bld, in.wall_u, in.world.z - wall.centroid.z, distance, half),
        window_glow_px(bld, distance),
    );
    return out;
}

// Roofs share the walls' building cutoff via a per-vertex centroid.
struct RoofOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_roof(
    @location(0) position: vec3<f32>,
    @location(1) color: vec3<f32>,
    @location(2) centroid: vec2<f32>,
) -> RoofOut {
    var out: RoofOut;
    if (too_far(centroid)) {
        out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        return out;
    }
    out.clip = frame.view_proj * vec4<f32>(position, 1.0);
    out.color = color;
    return out;
}

@fragment
fn fs_roof(in: RoofOut) -> SurfaceTargets {
    var out: SurfaceTargets;
    out.albedo = vec4<f32>(in.color, select(0.0, ROOF_SURFACE, frame.relief_color.w > 0.0));
    out.window = vec4<f32>(0.0);
    return out;
}
