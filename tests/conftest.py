"""Shared test fixtures for Streets at Night test suite."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np  # noqa: E402
import pygame  # noqa: E402
import pygame_gui  # noqa: E402
import pytest  # noqa: E402
from imgui_bundle import imgui  # noqa: E402

from streets_at_night.config.defaults import DEFAULTS  # noqa: E402
from streets_at_night.config.schema import (  # noqa: E402
    AtmosphereConfig,
    LightConfig,
    SceneConfig,
    StarsConfig,
)
from streets_at_night.config.serde import dataclass_from_dict  # noqa: E402
from streets_at_night.models.road_segment import BridgeSpan, RoadSegment  # noqa: E402
from streets_at_night.models.road_types import RoadType  # noqa: E402
from streets_at_night.models.terrain import Terrain  # noqa: E402


@pytest.fixture
def headless_pygame():
    """Initialise pygame under the dummy video driver, torn down after the test."""
    pygame.init()
    pygame.display.set_mode((1440, 900))
    yield
    pygame.quit()


@pytest.fixture
def headless_manager(headless_pygame):
    """Provide a headless pygame display + pygame_gui UIManager, torn down after the test."""
    return pygame_gui.UIManager((1440, 900))


@pytest.fixture
def light_config() -> LightConfig:
    """Return a default LightConfig built from DEFAULTS for use in SceneConfig fixtures."""
    return dataclass_from_dict(LightConfig, DEFAULTS["lights"])


@pytest.fixture
def atmosphere_config() -> AtmosphereConfig:
    """Return a default AtmosphereConfig built from DEFAULTS for use in SceneConfig fixtures."""
    return dataclass_from_dict(AtmosphereConfig, DEFAULTS["atmosphere"])


@pytest.fixture
def stars_config() -> StarsConfig:
    """Return a default StarsConfig built from DEFAULTS for use in SceneConfig fixtures."""
    return dataclass_from_dict(StarsConfig, DEFAULTS["stars"])


@pytest.fixture
def default_scene_config() -> SceneConfig:
    """Return a full SceneConfig built from DEFAULTS (includes [windows] and its styles)."""
    return dataclass_from_dict(SceneConfig, DEFAULTS)


@pytest.fixture
def ridge_terrain() -> Terrain:
    """A 10 km square plain at 100 m with an east-west ridge along y = 0.

    The ridge is 500 m high at its crest and falls evenly to the plain 1 km
    north and south of it.
    """
    y = np.arange(-5000.0, 5001.0, 100.0)
    profile = 100.0 + 400.0 * np.maximum(1.0 - np.abs(y) / 1000.0, 0.0)
    heights = np.repeat(profile[:, None], len(y), axis=1).astype(np.float32)
    return Terrain((-5000.0, -5000.0), 100.0, heights)


@pytest.fixture
def valley_terrain() -> Terrain:
    """A 10 km square plain at 100 m with a north-south valley along x = 0.

    The valley is 30 m deep and falls evenly from the plain 100 m either side.
    """
    x = np.arange(-5000.0, 5001.0, 50.0)
    profile = 100.0 - 30.0 * np.maximum(1.0 - np.abs(x) / 100.0, 0.0)
    return Terrain((-5000.0, -5000.0), 50.0, np.tile(profile, (len(x), 1)).astype(np.float32))


@pytest.fixture
def valley_bridge() -> list[RoadSegment]:
    """An east-west road along y = 0 bridging the valley from x = -100 to 100."""
    x = [-1000.0, -100.0, 100.0, 1000.0]
    return [RoadSegment(
        geometry=np.array([[value, 0.0, 0.0] for value in x]), road_type=RoadType.HIGHWAY,
        width=10.0, bridge_spans=(BridgeSpan(1, 2, 1),),
    )]


@pytest.fixture
def imgui_context():
    """A Dear ImGui context with no window, GPU, or ini file; destroyed after the test."""
    context = imgui.create_context()
    io = imgui.get_io()
    io.set_ini_filename("")
    io.display_size = imgui.ImVec2(1280, 800)
    io.delta_time = 1 / 60
    io.backend_flags |= imgui.BackendFlags_.renderer_has_textures.value
    yield context
    imgui.destroy_context(context)


@pytest.fixture
def press_command_key(imgui_context):
    """A function that queues Cmd + a key going down, as on a Mac.

    It sends what wgpu's ImGui backend sends for the Cmd key (the Super key and
    the Super modifier) with ImGui's macOS key behavior on, whatever the
    platform running the tests.
    """
    io = imgui.get_io()
    io.config_mac_osx_behaviors = True

    def press(key: imgui.Key, shift: bool = False) -> None:
        """Queue the key-down events for Cmd (+ Shift) + key."""
        held = [imgui.Key.left_super, imgui.Key.mod_super]
        if shift:
            held += [imgui.Key.left_shift, imgui.Key.mod_shift]
        for pressed in [*held, key]:
            io.add_key_event(pressed, True)

    return press


@pytest.fixture
def imgui_frame(imgui_context):
    """Open one Dear ImGui frame in the headless context; render it after the test."""
    imgui.new_frame()
    yield
    imgui.render()
