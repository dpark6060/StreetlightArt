# Radical
"""Unit tests for streets_at_night.gpu.window_buffers (and the WGSL that reads them)."""

from pathlib import Path

import numpy as np
import pytest

from streets_at_night.config.defaults import DEFAULTS
from streets_at_night.config.schema import SceneConfig
from streets_at_night.config.serde import dataclass_from_dict
from streets_at_night.gpu.window_buffers import (
    WINDOW_BUILDING_FLOATS,
    WINDOW_FLOOR_FLOATS,
    pack_window_table,
)
from streets_at_night.rendering.color_space import srgb255_to_linear
from streets_at_night.rendering.window_table import (
    BuildingKeys,
    build_window_table,
    get_window_draws,
)
from streets_at_night.utils.colors import kelvin_to_rgb

try:
    import wgpu

    from streets_at_night.gpu.renderer import get_device

    _DEVICE = get_device()
except Exception:  # noqa: BLE001 — any adapter failure means no GPU here
    _DEVICE = None

_SHADER_DIR = Path(__file__).parent.parent / "src/streets_at_night/gpu/shaders"


@pytest.fixture
def table():
    """A table over a house, an office block and a tower (grouped floors)."""
    windows = dataclass_from_dict(SceneConfig, DEFAULTS).windows
    keys = BuildingKeys(
        seed=np.array([11, 22, 33], dtype=np.uint32),
        height=np.array([6.0, 20.0, 120.0]),
        zone_class=np.array(["residential", "commercial", "commercial"]),
    )
    return build_window_table(keys, windows)


def test_pack_window_table_layout(table):
    """The WGSL WindowBuilding struct reads these exact slots."""
    # Act
    buildings, floors = pack_window_table(table)

    # Assert
    assert buildings.shape == (3, WINDOW_BUILDING_FLOATS)
    assert floors.shape == (len(table.floor_kelvin), WINDOW_FLOOR_FLOATS)
    np.testing.assert_array_equal(buildings[:, 0], table.floor_height)
    np.testing.assert_array_equal(buildings[:, 2], table.rows)
    np.testing.assert_array_equal(buildings[:, 7], table.jitter_k)
    np.testing.assert_array_equal(buildings[:, 11], table.lit_fraction)
    np.testing.assert_array_equal(buildings[:, 13].view(np.uint32), table.floor_start)
    np.testing.assert_array_equal(buildings[:, 14].view(np.uint32), table.seed)
    np.testing.assert_array_equal(floors[:, 1], table.floor_lit_p)


def test_pack_window_table_empty_table_still_has_one_row():
    """WebGPU rejects empty storage buffers."""
    # Arrange
    windows = dataclass_from_dict(SceneConfig, DEFAULTS).windows
    empty = BuildingKeys(
        seed=np.zeros(0, dtype=np.uint32), height=np.zeros(0), zone_class=np.zeros(0, dtype=str)
    )

    # Act
    buildings, floors = pack_window_table(build_window_table(empty, windows))

    # Assert
    assert buildings.shape == (1, WINDOW_BUILDING_FLOATS)
    assert floors.shape == (1, WINDOW_FLOOR_FLOATS)


def _get_cells(table) -> np.ndarray:
    """Every (building, edge, row, col) for 3 edges and 12 columns per building.

    Args:
        table: Window table.

    Returns:
        np.ndarray: (N, 4) uint32 cells.
    """
    cells = [
        (b, edge, row, col)
        for b in range(len(table.seed))
        for edge in range(3)
        for row in range(int(table.rows[b]))
        for col in range(12)
    ]
    return np.array(cells, dtype=np.uint32)


def _get_cpu_emission(table, cells: np.ndarray) -> np.ndarray:
    """Linear emission of each cell from the CPU draws (zero when unlit).

    Args:
        table: Window table.
        cells: (N, 4) (building, edge, row, col).

    Returns:
        np.ndarray: (N, 3) float64.
    """
    out = np.zeros((len(cells), 3))
    for i, (b, edge, row, col) in enumerate(cells):
        draws = get_window_draws(table, int(b), int(edge), np.array([row]), np.array([col]))
        if draws.lit[0]:
            rgb = srgb255_to_linear(kelvin_to_rgb(float(draws.kelvin[0]), float(table.saturation[b])))
            out[i] = np.array(rgb) * float(draws.brightness[0])
    return out


@pytest.mark.skipif(_DEVICE is None, reason="no wgpu adapter")
def test_wgsl_cell_emission_matches_cpu_draws(table):
    """Same lit windows and the same colors in both renderers, window for window."""
    # Arrange
    cells = _get_cells(table)
    source = "".join(
        (_SHADER_DIR / name).read_text() for name in ("city_common.wgsl", "city_buildings.wgsl")
    ) + """
@group(1) @binding(0) var<storage, read> cells: array<vec4<u32>>;
@group(1) @binding(1) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(1)
fn probe(@builtin(global_invocation_id) id: vec3<u32>) {
    let cell = cells[id.x];
    var wall: Wall;
    wall.info = vec4<f32>(bitcast<f32>(cell.x), f32(cell.y), 0.0, 0.0);
    let bld = window_buildings[cell.x];
    out[id.x] = vec4<f32>(cell_emission(wall, bld, f32(cell.z), f32(cell.w)), 0.0);
}
"""
    device = _DEVICE
    packed_buildings, packed_floors = pack_window_table(table)
    storage = wgpu.BufferUsage.STORAGE

    def upload(array):
        return device.create_buffer_with_data(data=np.ascontiguousarray(array), usage=storage)

    out = device.create_buffer(size=len(cells) * 16, usage=storage | wgpu.BufferUsage.COPY_SRC)
    pipeline = device.create_compute_pipeline(
        layout="auto",
        compute={"module": device.create_shader_module(code=source), "entry_point": "probe"},
    )
    groups = [
        device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[
                {"binding": 2, "resource": {"buffer": upload(packed_buildings)}},
                {"binding": 3, "resource": {"buffer": upload(packed_floors)}},
            ],
        ),
        device.create_bind_group(
            layout=pipeline.get_bind_group_layout(1),
            entries=[
                {"binding": 0, "resource": {"buffer": upload(cells)}},
                {"binding": 1, "resource": {"buffer": out}},
            ],
        ),
    ]

    # Act
    encoder = device.create_command_encoder()
    compute_pass = encoder.begin_compute_pass()
    compute_pass.set_pipeline(pipeline)
    for index, group in enumerate(groups):
        compute_pass.set_bind_group(index, group)
    compute_pass.dispatch_workgroups(len(cells))
    compute_pass.end()
    device.queue.submit([encoder.finish()])
    gpu = np.frombuffer(device.queue.read_buffer(out), dtype=np.float32).reshape(-1, 4)[:, :3]

    # Assert
    cpu = _get_cpu_emission(table, cells)
    gpu_lit = gpu.sum(axis=1) > 0.0
    cpu_lit = cpu.sum(axis=1) > 0.0
    assert gpu_lit.any() and not gpu_lit.all()
    np.testing.assert_array_equal(gpu_lit, cpu_lit)
    # The CPU's kelvin_to_rgb rounds to 8-bit sRGB; the shader stays float (~1% apart).
    np.testing.assert_allclose(gpu, cpu, rtol=0.02, atol=1e-3)
