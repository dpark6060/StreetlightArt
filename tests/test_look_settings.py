# Radical
"""Every picture setting in Studio must change the picture, with every vibe on too.

The settings are found by reading Studio's own lists, so a new one is checked
without touching this file. One that a vibe replaces carries a ``vibe_note``, which
grays it out in Studio; then it must change nothing. Skipped without a wgpu adapter.

A setting that changes nothing even without a vibe means the test scene lacks what
it acts on: add that to ``_build_scene`` or ``_build_config``.
"""

import copy
import dataclasses
import typing as t
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

pytest.importorskip("wgpu")

from streets_at_night.camera.camera import Camera
from streets_at_night.config.defaults import DEFAULTS
from streets_at_night.config.schema import FloatRange, SceneConfig
from streets_at_night.config.serde import dataclass_from_dict
from streets_at_night.config.ui_meta import LIGHTS, RENDER, WINDOWS
from streets_at_night.config.vibe_schema import VibeConfig
from streets_at_night.config.vibes import VIBES
from streets_at_night.gpu import city_renderer
from streets_at_night.gpu.studio_controls import apply_edit
from streets_at_night.gpu.studio_spec import Field, Section, build_sections, get_value
from streets_at_night.gpu.ui.inspector import (
    GROUP,
    get_inspector_rows,
    set_field_value,
    to_widget_value,
)
from streets_at_night.gpu.ui.widgets import CONTROLS
from streets_at_night.models.building import Building
from streets_at_night.models.illumination import BeamIllumination
from streets_at_night.models.light_source import LightSource, LightTag
from streets_at_night.models.terrain import Terrain
from streets_at_night.models.water import Water, WaterBody, WaterKind

try:
    from streets_at_night.gpu.city_view import CityView
    from streets_at_night.gpu.renderer import get_device

    _DEVICE = get_device()
except Exception:  # noqa: BLE001 — any adapter failure means no GPU here
    _DEVICE = None

pytestmark = pytest.mark.skipif(_DEVICE is None, reason="no wgpu adapter")

# Tall enough for an outline to be more than one pixel wide.
_SIZE = (1280, 720)

# Edits that show on the next frame. The others move lights or rebuild geometry,
# before any look sees them.
_LIVE_WORK = (RENDER, LIGHTS, WINDOWS)

# Menus whose sections set the picture as a whole. The rest tune one kind of lamp.
_CATEGORIES = ("Buildings", "Scene")

# Moves lights in the live view only, before any look sees them.
_LIVE_VIEW_GROUPS = ("Shimmer",)


class _Setting(t.NamedTuple):
    """One row of a Studio panel.

    Attributes:
        name: Dotted path, for the test's name.
        control: Widget kind.
        lo: Slider minimum.
        hi: Slider maximum.
        options: Choices of a combo.
        work: What an edit redoes.
        vibe_note: Set when it does nothing while a vibe is on.
        read: Gets its widget value from a config.
        write: Puts a widget value into a config.
    """

    name: str
    control: str
    lo: float
    hi: float
    options: tuple[str, ...]
    work: str
    vibe_note: str
    read: t.Callable[[SceneConfig], t.Any]
    write: t.Callable[[SceneConfig, t.Any], None]


def _build_config() -> SceneConfig:
    """Defaults with every effect on, and strong enough to see."""
    config = dataclass_from_dict(SceneConfig, DEFAULTS)
    config.stars.stars_enabled = True
    config.stars.brightness_min, config.stars.brightness_max = 0.3, 0.6
    config.atmosphere.glow_expansion_enabled = True
    config.atmosphere.illumination_brightness = 200
    config.lights.illumination.knee_start = 0.3
    config.windows.glow_fade_px = FloatRange(200.0, 400.0)
    for style in config.windows.styles.values():
        style.lit_fraction = 0.5
    for entry in config.lights.streetlights.highway:
        if entry.profile is not None:
            entry.profile.brightness_min = entry.profile.brightness_max = 3.0
            entry.profile.illumination_intensity = 3.0
    # Every other lamp is dim enough for the cutoff to drop.
    dim = config.lights.streetlights.highway[1].profile
    dim.brightness_min = dim.brightness_max = 0.4
    for vibe in config.vibes.values():
        vibe.windows.share = 0.5
        for time_of_day in (vibe.day, vibe.night):
            time_of_day.sky.stars = 1.0  # some skies start without stars
    # Weather is off until its own settings are tested. Low thin clouds let light from
    # their tops through, and a strike in view shows in a still picture.
    config.weather.clouds.base_m = 300.0
    config.weather.clouds.density = 0.2
    config.weather.lightning.still_strike = 3
    config.weather.lightning.radius_km = 3.0
    config.weather.rain.direction = 60.0  # gusts only change a lean
    config.moon.enabled = True
    return config


def _build_scene() -> SimpleNamespace:
    """A level view north from 45 m up: near and far buildings, lamps, sky and horizon."""
    camera = Camera(
        position=np.array([0.0, -90.0, 45.0]), target=np.array([0.0, 0.0, 45.0]), fov_deg=60.0,
        aspect_ratio=_SIZE[0] / _SIZE[1], near=0.5, far=60000.0,
    )
    buildings = [
        Building(
            footprint=np.array([[x, y], [x + side, y], [x + side, y + side], [x, y + side]]),
            height=height, building_kind="retail", window_seed=seed, zone_class="commercial")
        for seed, (x, y, side, height) in enumerate([
            (-45.0, 0.0, 25.0, 60.0), (-15.0, 30.0, 25.0, 25.0), (20.0, 10.0, 20.0, 30.0),
            (200.0, 1500.0, 150.0, 150.0), (-400.0, 4000.0, 300.0, 300.0),
        ])
    ]
    places = [(x, y) for x in (-50.0, -8.0, 12.0, 45.0) for y in (-30.0, -20.0, 25.0)]
    places += [(x, 3000.0) for x in np.linspace(-1500.0, 1500.0, 40)]
    lights = [
        LightSource(
            position=np.array([x, y, 13.0]), color=(255, 200, 120), brightness=1.0, size=0.0,
            glow_radius=0.0, illumination_intensity=1.0, illumination=BeamIllumination(150.0),
            tag=LightTag("streetlight", "highway", i % 2))
        for i, (x, y) in enumerate(places)
    ]
    return SimpleNamespace(
        road_segments=[], dark_zones=[], commercial_zones=[], residential_zones=[],
        buildings=buildings, lights=lights, car_pairs=[], camera=camera, traffic=None,
    )


def _build_water() -> Water:
    """A lake in front of the lit building 1.5 km away, and one in front of the far lamps."""
    polygons = [shapely.box(-900.0, 60.0, 900.0, 1400.0), shapely.box(-1500.0, 2000.0, 1500.0, 2950.0)]
    return Water(tuple(
        WaterBody(polygon, shapely.get_coordinates(polygon), WaterKind.LAKE)
        for polygon in polygons))


def _get_section_setting(section: Section, field: Field) -> _Setting:
    """A row of a hand-written panel, found again in whatever config it is used on."""
    key = (section.category, section.group, section.title)

    def find(config: SceneConfig) -> Section:
        return next(
            s for s in build_sections(config) if (s.category, s.group, s.title) == key)

    def read(config: SceneConfig) -> t.Any:
        target = find(config).targets[0]
        value = get_value(target, field.attr)
        return (value, get_value(target, field.attr_max)) if field.attr_max else value

    return _Setting(
        f"{section.title}.{field.attr}", field.control, field.lo, field.hi, field.options,
        field.work, field.vibe_note, read,
        lambda config, value: apply_edit(find(config), field, value))


def _get_inspector_settings(
    cls: type, name: str, find: t.Callable[[SceneConfig], t.Any]
) -> list[_Setting]:
    """The rows of an inspector panel over a dataclass, nested ones included."""
    settings = []
    for row in get_inspector_rows(cls):
        path = f"{name}.{row.name}"
        if row.control == GROUP:
            settings += _get_inspector_settings(
                t.get_type_hints(cls)[row.name], path,
                lambda config, attr=row.name: getattr(find(config), attr))
        elif row.meta is not None and row.control in CONTROLS:
            settings.append(_Setting(
                path, row.control, row.meta.lo, row.meta.hi, row.meta.options, row.meta.work,
                row.meta.vibe_note,
                lambda config, attr=row.name: to_widget_value(getattr(find(config), attr)),
                lambda config, value, attr=row.name: set_field_value(find(config), attr, value)))
    return settings


def _get_shared_settings() -> list[_Setting]:
    """Every setting outside the vibes' own panels that acts on the next frame."""
    config = _build_config()
    settings = [
        _get_section_setting(section, field)
        for section in build_sections(config)
        if section.category in _CATEGORIES and section.group not in _LIVE_VIEW_GROUPS
        for field in section.fields
    ]
    for member in dataclasses.fields(SceneConfig):
        value = getattr(config, member.name)
        if dataclasses.is_dataclass(value):
            settings += _get_inspector_settings(
                type(value), member.name, lambda c, attr=member.name: getattr(c, attr))
    return [s for s in settings if s.work in _LIVE_WORK]


def _get_vibe_settings() -> list[_Setting]:
    """Every setting a vibe has, found in whichever vibe a test puts under ``vibe``."""
    return _get_inspector_settings(VibeConfig, "vibe", lambda config: config.vibes["tested"])


def _get_edits(setting: _Setting, value: t.Any) -> list[t.Any]:
    """Values clearly different from the present one, for its kind of control."""
    if setting.control == "checkbox":
        return [not value]
    if setting.control == "combo":
        return [option for option in setting.options if option != value]
    if setting.control == "color":
        # Colors are hex, or 0-255 triples in a few older settings.
        if isinstance(value, str):
            return ["#00FF00", "#FF0000", "#0000FF"]
        return [(0, 255, 0), (255, 0, 0), (0, 0, 255)]
    ends = [type(value)(end) if isinstance(value, int) else end for end in (setting.lo, setting.hi)]
    if setting.control == "range":
        return [(end, end) for end in ends]
    return ends


def _get_vibe_ids() -> list[tuple[str, bool]]:
    """Every vibe by day and by night."""
    return [(vibe.name, is_night) for vibe in VIBES for is_night in (False, True)]


class _Studio:
    """Renders the test scene and routes edits the way Studio does."""

    def __init__(self) -> None:
        """Upload the scene."""
        self.config = _build_config()
        self.config.vibes["tested"] = copy.deepcopy(self.config.vibes[VIBES[0].name])
        self._scene = _build_scene()
        self._view = CityView(
            self._scene, self.config, "rgba8unorm", Terrain.flat((-60000.0, -60000.0), 120000.0),
            device=_DEVICE, water=_build_water())
        self._before: dict[tuple | None, np.ndarray] = {}

    def set_weather(self, is_on: bool) -> None:
        """Switch all weather on or off, for the settings that need it or don't."""
        weather = self.config.weather
        if weather.is_on != is_on:
            for part in (weather.rain, weather.snow, weather.clouds, weather.lightning):
                part.enabled = is_on
            self._before.clear()

    def render(self, look: tuple[str, bool] | None) -> np.ndarray:
        """The scene without a vibe (None), or with (vibe name, is it night)."""
        vibe = None
        if look is not None:
            vibe = self.config.vibes[look[0]]
            vibe.is_night = look[1]
        return self._view.render_image(self._scene.camera, _SIZE, vibe=vibe).astype(int)

    def render_unedited(self, look: tuple[str, bool] | None) -> np.ndarray:
        """As ``render``, remembered from before any edit."""
        if look not in self._before:
            self._before[look] = self.render(look)
        return self._before[look]

    def write(self, setting: _Setting, value: t.Any) -> None:
        """Edit a setting and redo the work its tag asks for, no more."""
        setting.write(self.config, value)
        if setting.work == LIGHTS:
            self._view.refresh_lights()
        if setting.work == WINDOWS:
            self._view.refresh_windows()

    def get_changes(
        self, setting: _Setting, looks: t.Sequence[tuple[str, bool] | None]
    ) -> dict[tuple[str, bool] | None, list[int]]:
        """Pixels each edit of a setting changes in each look, the setting then put back.

        Returns:
            One count per edit in ``_get_edits``, by look.
        """
        for look in looks:
            self.render_unedited(look)
        original = copy.deepcopy(setting.read(self.config))
        changes: dict = {look: [] for look in looks}
        try:
            for edit in _get_edits(setting, original):
                self.write(setting, edit)
                for look in looks:
                    diff = self.render(look) - self.render_unedited(look)
                    changes[look].append(int(np.count_nonzero(diff.any(axis=-1))))
        finally:
            self.write(setting, original)
        return changes


@pytest.fixture(scope="module")
def studio() -> t.Iterator[_Studio]:
    """One uploaded scene for every setting, with a made-up moon map (the real one is not in git)."""
    seas = np.full((64, 64), 255, dtype=np.uint8)
    seas[:32, :32] = 0
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(city_renderer, "load_moon_mips", lambda: [seas])
        yield _Studio()


@pytest.mark.parametrize("setting", _get_shared_settings(), ids=lambda s: s.name)
def test_setting_acts_in_every_vibe_or_says_it_does_not(studio, setting):
    # Arrange
    studio.set_weather(setting.name.startswith("weather."))

    # Act
    changes = studio.get_changes(setting, [None, *_get_vibe_ids()])

    # Assert: what the edits do without a vibe, they do with one; a replaced setting does nothing
    plain = changes.pop(None)
    assert max(plain) > 0, "changes nothing even without a vibe: the test scene lacks what it acts on"
    for look, counts in changes.items():
        if setting.vibe_note:
            assert max(counts) == 0, f"grayed out in Studio, but works in {look}"
        else:
            shown = [count for count, without in zip(counts, plain) if without > 0]
            assert max(shown) > 0, f"does nothing in {look}"


@pytest.mark.parametrize("setting", _get_vibe_settings(), ids=lambda s: s.name)
@pytest.mark.parametrize("vibe", VIBES, ids=lambda vibe: vibe.name)
def test_every_vibe_setting_changes_the_vibe(studio, vibe, setting):
    # Arrange: a fresh copy, which the settings' paths point at
    studio.set_weather(False)
    tested = vibe.build_config()
    tested.windows.share = 0.5
    studio.config.vibes["tested"] = tested
    look = ("tested", ".night." in setting.name)
    studio._before.pop(look, None)

    # Act
    if setting.name == "vibe.is_night":
        counts = [np.count_nonzero(studio.render(("tested", True)) - studio.render(("tested", False)))]
    else:
        counts = studio.get_changes(setting, [look])[look]

    # Assert
    assert max(counts) > 0
