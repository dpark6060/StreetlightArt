// Works out the light that lit windows cast on their wall, once per window
// setup (gpu/window_glow.py). Needs city_common.wgsl and city_windows.wgsl.
//
// The light spreads as a gaussian, which splits into a pass along each row and
// one up each column. Light that would land past the end of a wall is lost.

struct Settings {
    reach: f32,        // how far the light spreads (m), two standard deviations
    row_of_walls: f32, // walls handled by one row of workgroups
};

@group(1) @binding(0) var<uniform> settings: Settings;
@group(1) @binding(1) var<storage, read> first_cells: array<u32>;
@group(1) @binding(2) var<storage, read> source: array<u32>;
@group(1) @binding(3) var<storage, read_write> result: array<u32>;

// Past this many standard deviations the gaussian is dropped.
const TAIL: f32 = 3.0;

struct WallCells {
    first: u32,
    rows: i32,
    cols: i32,
    grid: Grid,
};

fn get_cells(wall_id: u32) -> WallCells {
    let wall = walls[wall_id];
    let grid = window_grid(wall, window_buildings[bitcast<u32>(wall.info.x)]);
    return WallCells(first_cells[wall_id], i32(grid.rows), i32(grid.cols), grid);
}

fn get_wall_id(id: vec3<u32>) -> u32 {
    return id.x + id.y * u32(settings.row_of_walls);
}

// Weight of a cell `steps` away, for cells `spacing` meters apart.
fn get_weight(steps: i32, spacing: f32) -> f32 {
    let away = 2.0 * f32(steps) * spacing / settings.reach;
    return exp(-0.5 * away * away);
}

fn get_tail(spacing: f32) -> i32 {
    return i32(ceil(TAIL * 0.5 * settings.reach / spacing));
}

// Sum of every weight, so that spreading adds no light.
fn get_total_weight(spacing: f32) -> f32 {
    var total = 1.0;
    for (var i = 1; i <= get_tail(spacing); i = i + 1) {
        total += 2.0 * get_weight(i, spacing);
    }
    return total;
}

// Each cell's own window: its light, averaged over the wall of the cell.
@compute @workgroup_size(64)
fn store_windows(@builtin(global_invocation_id) id: vec3<u32>) {
    let wall_id = get_wall_id(id);
    if (wall_id >= arrayLength(&walls)) {
        return;
    }
    let cells = get_cells(wall_id);
    let wall = walls[wall_id];
    let bld = window_buildings[bitcast<u32>(wall.info.x)];
    let share = window_share(cells.grid);
    for (var row = 0; row < cells.rows; row = row + 1) {
        for (var col = 0; col < cells.cols; col = col + 1) {
            result[cells.first + u32(row * cells.cols + col)] =
                pack_light(share * cell_emission(wall, bld, f32(row), f32(col)));
        }
    }
}

@compute @workgroup_size(64)
fn spread_across(@builtin(global_invocation_id) id: vec3<u32>) {
    let wall_id = get_wall_id(id);
    if (wall_id >= arrayLength(&walls)) {
        return;
    }
    let cells = get_cells(wall_id);
    let tail = get_tail(cells.grid.pitch);
    let total = get_total_weight(cells.grid.pitch);
    for (var row = 0; row < cells.rows; row = row + 1) {
        for (var col = 0; col < cells.cols; col = col + 1) {
            var sum = vec3<f32>(0.0);
            for (var c = max(col - tail, 0); c <= min(col + tail, cells.cols - 1); c = c + 1) {
                sum += get_weight(c - col, cells.grid.pitch)
                    * unpack_light(source[cells.first + u32(row * cells.cols + c)]);
            }
            result[cells.first + u32(row * cells.cols + col)] = pack_light(sum / total);
        }
    }
}

@compute @workgroup_size(64)
fn spread_up(@builtin(global_invocation_id) id: vec3<u32>) {
    let wall_id = get_wall_id(id);
    if (wall_id >= arrayLength(&walls)) {
        return;
    }
    let cells = get_cells(wall_id);
    let tail = get_tail(cells.grid.floor_h);
    let total = get_total_weight(cells.grid.floor_h);
    for (var row = 0; row < cells.rows; row = row + 1) {
        for (var col = 0; col < cells.cols; col = col + 1) {
            var sum = vec3<f32>(0.0);
            for (var r = max(row - tail, 0); r <= min(row + tail, cells.rows - 1); r = r + 1) {
                sum += get_weight(r - row, cells.grid.floor_h)
                    * unpack_light(source[cells.first + u32(r * cells.cols + col)]);
            }
            result[cells.first + u32(row * cells.cols + col)] = pack_light(sum / total);
        }
    }
}
