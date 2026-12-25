# Radical
"""Uniform blocks: packing by name, and the same members in Python as in the shaders."""

import re
from pathlib import Path

import numpy as np
import pytest

from streets_at_night.gpu import city_frame
from streets_at_night.gpu.bolts import BOLT_BLOCK
from streets_at_night.gpu.city_frame import FRAME_BLOCK
from streets_at_night.gpu.clouds import CLOUD_BLOCK
from streets_at_night.gpu.fixed_lights import LIGHT_BLOCK
from streets_at_night.gpu.night_sky import MOON_BLOCK
from streets_at_night.gpu.precipitation import FALL_BLOCK
from streets_at_night.gpu.uniform_block import UniformBlock
from streets_at_night.gpu.vibe_uniforms import VIBE_BLOCK
from streets_at_night.gpu.water_frame import WATER_BLOCK
from streets_at_night.gpu.weather_frame import WEATHER_BLOCK

_SHADERS = Path(city_frame.__file__).parent / "shaders"
_VEC4S = {"vec4<f32>": 1, "mat4x4<f32>": 4}


@pytest.fixture
def block() -> UniformBlock:
    """One vec4, then two."""
    return UniformBlock({"first": 1, "second": 2})


def _read_struct(file_name: str, struct: str) -> dict[str, int]:
    """The members of a WGSL struct, in order, and how many vec4s each takes."""
    text = re.sub(r"//.*", "", (_SHADERS / file_name).read_text())
    body = re.search(rf"struct {struct} \{{(.*?)\}}", text, re.DOTALL).group(1)
    members = {}
    for name, kind in re.findall(r"(\w+):\s*(array<vec4<f32>, \d+>|[\w<>]+),", body):
        array = re.fullmatch(r"array<vec4<f32>, (\d+)>", kind)
        members[name] = int(array.group(1)) if array else _VEC4S[kind]
    return members


@pytest.mark.parametrize(
    "block, file_name, struct",
    [
        (FRAME_BLOCK, "city_common.wgsl", "Frame"), (VIBE_BLOCK, "city_neon.wgsl", "Neon"),
        (WEATHER_BLOCK, "city_weather.wgsl", "Weather"), (FALL_BLOCK, "city_fall.wgsl", "Fall"),
        (CLOUD_BLOCK, "city_cloud_layer.wgsl", "Clouds"), (BOLT_BLOCK, "city_bolts.wgsl", "Bolt"),
        (WATER_BLOCK, "city_waves.wgsl", "Water"),
        (LIGHT_BLOCK, "city_fixed_lights.wgsl", "LightFrame"),
        (MOON_BLOCK, "city_night_moon.wgsl", "Moon"),
    ],
    ids=["frame", "vibe", "weather", "fall", "clouds", "bolt", "water", "lights", "moon"],
)
def test_block_has_the_shaders_members_in_the_shaders_order(block, file_name, struct):
    """A member added on one side only would shift every one after it."""
    assert list(block.members.items()) == list(_read_struct(file_name, struct).items())


def test_pack_then_unpack_gives_the_values_by_name(block):
    # Act: given in another order than the struct's
    data = block.pack({"second": np.arange(8.0), "first": (9.0, 8.0, 7.0, True)})
    values = block.unpack(data)

    # Assert
    assert len(data) == block.size == 48
    np.testing.assert_array_equal(values["first"], [9.0, 8.0, 7.0, 1.0])
    np.testing.assert_array_equal(values["second"], [[0, 1, 2, 3], [4, 5, 6, 7]])


@pytest.mark.parametrize(
    "values",
    [{"first": (0.0,) * 4}, {"first": (0.0,) * 4, "second": (0.0,) * 8, "third": (0.0,) * 4},
     {"first": (0.0,) * 3, "second": (0.0,) * 8}],
    ids=["missing", "unknown", "too_short"],
)
def test_pack_wrong_members_raises(block, values):
    with pytest.raises(ValueError):
        block.pack(values)
