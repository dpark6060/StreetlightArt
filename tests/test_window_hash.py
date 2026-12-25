# Radical
"""Unit tests for streets_at_night.rendering.window_hash."""

import re
from pathlib import Path

import numpy as np
import pytest

from streets_at_night.rendering.window_hash import rand01

try:
    import wgpu

    from streets_at_night.gpu.renderer import get_device

    _DEVICE = get_device()
except Exception:  # noqa: BLE001 — any adapter failure means no GPU here
    _DEVICE = None

_WGSL = (
    Path(__file__).parent.parent / "src/streets_at_night/gpu/shaders/city_windows.wgsl"
).read_text()

# Keys covering zero, the per-building/per-run sentinels, and large seeds.
_KEYS = np.array(
    [
        [0, 0, 0, 0, 1],
        [7, 2, 3, 4, 2],
        [4294967295, 0xFFFFFFFF, 0, 0, 10],
        [123456789, 0xFFFFFFFE, 17, 0, 31],
        [2**31 + 5, 5, 60, 12, 3],
    ],
    dtype=np.uint32,
)


def test_rand01_is_deterministic_and_in_unit_interval():
    """Both renderers rebuild windows from scratch every frame, so draws must repeat."""
    # Act
    first = rand01(_KEYS[:, 0], _KEYS[:, 1], _KEYS[:, 2], _KEYS[:, 3], 5)
    second = rand01(_KEYS[:, 0], _KEYS[:, 1], _KEYS[:, 2], _KEYS[:, 3], 5)

    # Assert
    assert np.array_equal(first, second)
    assert first.dtype == np.float32
    assert ((first >= 0.0) & (first <= 1.0)).all()


def test_rand01_scalar_key_matches_array_element():
    """The table draws per building (arrays) and per window (scalar seed + arrays)."""
    # Act
    array = rand01(np.array([7, 8], dtype=np.uint32), 2, 3, 4, 1)
    scalar = rand01(7, 2, 3, 4, 1)

    # Assert
    assert scalar == array[0]


def test_rand01_salt_changes_the_draw():
    """Lit, Kelvin and brightness share a key and differ only by salt."""
    # Act
    draws = [float(rand01(7, 2, 3, 4, salt)) for salt in (1, 2, 3)]

    # Assert
    assert len(set(draws)) == 3


def test_rand01_spread_is_roughly_uniform():
    """A skewed hash would bias every lit share away from its configured value."""
    # Act
    draws = rand01(np.arange(20000, dtype=np.uint32), 0, 0, 0, 1)

    # Assert
    assert draws.mean() == pytest.approx(0.5, abs=0.01)
    assert (draws < 0.25).mean() == pytest.approx(0.25, abs=0.01)


def _get_wgsl_hash_functions() -> str:
    """The pcg and rand01 functions, cut from the windows' shader.

    Returns:
        str: WGSL source of the two functions.
    """
    match = re.search(r"fn pcg\(.*?\n}\n\nfn rand01\(.*?\n}\n", _WGSL, re.DOTALL)
    assert match is not None
    return match.group(0)


@pytest.mark.skipif(_DEVICE is None, reason="no wgpu adapter")
def test_rand01_matches_the_wgsl_hash_exactly():
    """CPU and GPU windows only match if both renderers draw identical numbers."""
    # Arrange
    shader = _get_wgsl_hash_functions() + """
@group(0) @binding(0) var<storage, read> keys: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> salts: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let k = keys[id.x];
    out[id.x] = rand01(k.x, k.y, k.z, k.w, salts[id.x]);
}
"""
    device = _DEVICE
    count = len(_KEYS)
    key_buffer = device.create_buffer_with_data(
        data=np.ascontiguousarray(_KEYS[:, :4]), usage=wgpu.BufferUsage.STORAGE
    )
    salt_buffer = device.create_buffer_with_data(
        data=np.ascontiguousarray(_KEYS[:, 4]), usage=wgpu.BufferUsage.STORAGE
    )
    out_buffer = device.create_buffer(
        size=count * 4, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
    )
    pipeline = device.create_compute_pipeline(
        layout="auto",
        compute={"module": device.create_shader_module(code=shader), "entry_point": "main"},
    )
    bind_group = device.create_bind_group(
        layout=pipeline.get_bind_group_layout(0),
        entries=[
            {"binding": i, "resource": {"buffer": buffer}}
            for i, buffer in enumerate((key_buffer, salt_buffer, out_buffer))
        ],
    )

    # Act
    encoder = device.create_command_encoder()
    compute_pass = encoder.begin_compute_pass()
    compute_pass.set_pipeline(pipeline)
    compute_pass.set_bind_group(0, bind_group)
    compute_pass.dispatch_workgroups(count)
    compute_pass.end()
    device.queue.submit([encoder.finish()])
    gpu = np.frombuffer(device.queue.read_buffer(out_buffer), dtype=np.float32)

    # Assert
    cpu = np.array([rand01(*key[:4], int(key[4])) for key in _KEYS], dtype=np.float32)
    np.testing.assert_array_equal(gpu, cpu)
