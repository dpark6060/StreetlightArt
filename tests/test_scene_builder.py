# Radical
"""Unit tests for streets_at_night.placement.scene_builder.populate_lights."""

import random
from unittest import mock

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString

from streets_at_night.camera.camera import Camera
from streets_at_night.camera.coordinates import create_transformer
from streets_at_night.config.defaults import DEFAULTS
from streets_at_night.config.serde import dataclass_from_dict
from streets_at_night.config.schema import (
    AtmosphereConfig,
    BoundsConfig,
    CameraConfig,
    ColorPoolConfig,
    HouseConfig,
    LightConfig,
    QualityPreset,
    RoadStyleConfig,
    RoadStyleEntry,
    RoadsConfig,
    SceneConfig,
    ZoneColorsConfig,
    ZoneConfig,
)
from streets_at_night.models.illumination import ConeIllumination
from streets_at_night.models.light_source import LightSource
from streets_at_night.models.road_segment import BridgeSpan, RoadSegment
from streets_at_night.models.road_types import RoadType
from streets_at_night.placement.scene_builder import _road_keys, build_scene, populate_lights


def test_road_keys_prefers_ref_then_name_then_none():
    # Arrange
    import geopandas as gpd

    roads = gpd.GeoDataFrame({
        "ref": ["I 215", None, None],
        "name": ["Barstow Freeway", "Highland Avenue", None],
    })

    # Act
    keys = _road_keys(roads)

    # Assert
    assert keys == ["I 215", "Highland Avenue", None]


def test_road_keys_concurrent_ref_keys_on_first_route():
    # Arrange
    import geopandas as gpd

    roads = gpd.GeoDataFrame({"ref": ["I 215;CA 60"], "name": [None]})

    # Act
    keys = _road_keys(roads)

    # Assert
    assert keys == ["I 215"]


def test_road_keys_missing_columns_returns_none():
    # Arrange
    import geopandas as gpd

    roads = gpd.GeoDataFrame({"highway": ["motorway", "primary"]})

    # Act
    keys = _road_keys(roads)

    # Assert
    assert keys == [None, None]


@pytest.mark.parametrize("column, expected", [
    ({"bridge_spans": [(BridgeSpan(0, 1, 2),)]}, (BridgeSpan(0, 1, 2),)),
    ({}, ()),
])
@mock.patch("streets_at_night.placement.scene_builder.populate_lights", autospec=True,
            return_value=([], [], []))
def test_build_scene_carries_bridge_spans_to_segments(
    mock_populate, default_scene_config, column, expected
):
    """Roads without the column (data from before bridges existed) have no bridges."""
    # Arrange
    roads = gpd.GeoDataFrame(
        {"road_type": [RoadType.HIGHWAY], **column,
         "geometry": [LineString([(-117.30, 34.10), (-117.29, 34.10)])]},
        crs="EPSG:4326",
    )
    camera = mock.MagicMock(spec=Camera)

    # Act
    scene = build_scene(roads, create_transformer(34.10, -117.30), camera, default_scene_config)

    # Assert
    assert scene.road_segments[0].bridge_spans == expected


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def light_config() -> LightConfig:
    """Return a default LightConfig from project defaults."""
    return dataclass_from_dict(LightConfig, DEFAULTS["lights"])


@pytest.fixture
def zone_config() -> ZoneConfig:
    """Return a minimal ZoneConfig for testing."""
    return ZoneConfig(
        house=HouseConfig(
            exterior_colors=ColorPoolConfig(colors=[("#0D0A08", 1.0)]),
            yard_base_color="#060A04",
            yard_variation=2,
            footprint_coverage=0.65,
            lot_width=15.0,
            lot_depth=25.0,
            setback=10.0,
        ),
        colors=ZoneColorsConfig(
            commercial="#0A0A0C",
            industrial="#080808",
            park_forest="#040804",
            water="#040408",
            road_surface="#0C0C0C",
            default_ground="#080706",
        ),
        tile_size_meters=256.0,
        tile_resolution_px=64,
    )


@pytest.fixture
def scene_config(
    zone_config: ZoneConfig,
    light_config: LightConfig,
    atmosphere_config: AtmosphereConfig,
) -> SceneConfig:
    """Return a minimal SceneConfig for testing."""
    _style = RoadStyleConfig(
        highway=RoadStyleEntry(color="#141210", width=4),
        major_road=RoadStyleEntry(color="#121010", width=3),
        collector=RoadStyleEntry(color="#100E0E", width=2),
        residential=RoadStyleEntry(color="#0E0C0C", width=1),
        service=RoadStyleEntry(color="#0C0A0A", width=1),
        minor=RoadStyleEntry(color="#0A0908", width=1),
    )
    return SceneConfig(
        camera=CameraConfig(
            lat=34.2349,
            lon=-117.3116,
            altitude_ft=5186.0,
            target_lat=34.1,
            target_lon=-117.3,
            target_altitude_ft=0.0,
            fov=60.0,
        ),
        bounds=BoundsConfig(north=34.3, south=34.0, east=-117.1, west=-117.5),
        quality_presets={"low": QualityPreset(width=640, height=360)},
        seed=42,
        zones=zone_config,
        lights=light_config,
        roads=RoadsConfig(export=_style, preview=_style),
        atmosphere=atmosphere_config,
    )


def _make_mock_scene(segments: list, scene_config: SceneConfig) -> mock.MagicMock:
    """Create a mock Scene with the given segments and config."""
    scene = mock.MagicMock()
    scene.road_segments = segments
    scene.config = scene_config
    scene.commercial_zones = []
    scene.residential_zones = []
    return scene


def _make_straight_segment(road_type: RoadType, length: float = 500.0) -> RoadSegment:
    """Return a straight road segment of given length along the X axis."""
    return RoadSegment(
        geometry=np.array([[0.0, 0.0, 0.0], [length, 0.0, 0.0]]),
        road_type=road_type,
        width=8.0,
    )


# ---------------------------------------------------------------------------
# populate_lights — calls all placers
# ---------------------------------------------------------------------------


@mock.patch("streets_at_night.placement.scene_builder.place_streetlights")
@mock.patch("streets_at_night.placement.scene_builder.place_cars")
@mock.patch("streets_at_night.placement.scene_builder.place_commercial_lights")
def test_populate_lights_calls_streetlight_placer(
    mock_commercial, mock_cars, mock_streetlights, scene_config
):
    # Arrange
    mock_streetlights.return_value = []
    mock_cars.return_value = ([], [], None)
    mock_commercial.return_value = []
    segments = [_make_straight_segment(RoadType.HIGHWAY)]
    scene = _make_mock_scene(segments, scene_config)
    rng = random.Random(42)

    # Act
    populate_lights(scene, scene_config, rng)

    # Assert
    mock_streetlights.assert_called_once()


@mock.patch("streets_at_night.placement.scene_builder.place_streetlights")
@mock.patch("streets_at_night.placement.scene_builder.place_cars")
@mock.patch("streets_at_night.placement.scene_builder.place_commercial_lights")
def test_populate_lights_calls_car_placer(
    mock_commercial, mock_cars, mock_streetlights, scene_config
):
    # Arrange
    mock_streetlights.return_value = []
    mock_cars.return_value = ([], [], None)
    mock_commercial.return_value = []
    segments = [_make_straight_segment(RoadType.HIGHWAY)]
    scene = _make_mock_scene(segments, scene_config)
    rng = random.Random(42)

    # Act
    populate_lights(scene, scene_config, rng)

    # Assert
    mock_cars.assert_called_once()


@mock.patch("streets_at_night.placement.scene_builder.place_streetlights")
@mock.patch("streets_at_night.placement.scene_builder.place_cars")
@mock.patch("streets_at_night.placement.scene_builder.place_commercial_lights")
def test_populate_lights_calls_commercial_placer(
    mock_commercial, mock_cars, mock_streetlights, scene_config
):
    # Arrange
    mock_streetlights.return_value = []
    mock_cars.return_value = ([], [], None)
    mock_commercial.return_value = []
    scene = _make_mock_scene([], scene_config)
    rng = random.Random(42)

    # Act
    populate_lights(scene, scene_config, rng)

    # Assert
    mock_commercial.assert_called_once()


@mock.patch("streets_at_night.placement.scene_builder.place_streetlights")
@mock.patch("streets_at_night.placement.scene_builder.place_cars")
@mock.patch("streets_at_night.placement.scene_builder.place_commercial_lights")
def test_populate_lights_adds_all_lights_to_scene(
    mock_commercial, mock_cars, mock_streetlights, scene_config
):
    # Arrange
    street_light = LightSource(
        position=np.array([0.0, 0.0, 9.0]),
        color=(255, 160, 64),
        brightness=0.9,
        size=0.3,
        glow_radius=25.0,
        illumination_intensity=0.85,
        illumination=ConeIllumination(40.0, 2.0, 0.0),
    )
    car_light = LightSource(
        position=np.array([10.0, 0.0, 0.5]),
        color=(255, 255, 255),
        brightness=0.8,
        size=0.15,
        glow_radius=8.0,
        illumination_intensity=0.6,
        illumination=ConeIllumination(15.0, 2.0, 0.0),
    )
    mock_streetlights.return_value = [street_light]
    mock_cars.return_value = ([car_light], [], None)
    mock_commercial.return_value = []
    scene = _make_mock_scene([], scene_config)
    rng = random.Random(42)

    # Act
    populate_lights(scene, scene_config, rng)

    # Assert — add_lights called for each placer's result
    assert scene.add_lights.call_count == 3


@mock.patch("streets_at_night.placement.scene_builder.place_streetlights")
@mock.patch("streets_at_night.placement.scene_builder.place_cars")
@mock.patch("streets_at_night.placement.scene_builder.place_commercial_lights")
def test_populate_lights_adds_car_pairs_to_scene(
    mock_commercial, mock_cars, mock_streetlights, scene_config
):
    # Arrange
    mock_pair = mock.MagicMock()
    mock_streetlights.return_value = []
    mock_cars.return_value = ([], [mock_pair], None)
    mock_commercial.return_value = []
    scene = _make_mock_scene([], scene_config)
    rng = random.Random(42)

    # Act
    populate_lights(scene, scene_config, rng)

    # Assert — car pairs are registered with the scene
    scene.add_car_pairs.assert_called_once_with([mock_pair])


@mock.patch("streets_at_night.placement.scene_builder.place_streetlights")
@mock.patch("streets_at_night.placement.scene_builder.place_cars")
@mock.patch("streets_at_night.placement.scene_builder.place_commercial_lights")
def test_populate_lights_passes_road_segments_to_streetlight_placer(
    mock_commercial, mock_cars, mock_streetlights, scene_config
):
    # Arrange
    mock_streetlights.return_value = []
    mock_cars.return_value = ([], [], None)
    mock_commercial.return_value = []
    segments = [_make_straight_segment(RoadType.MAJOR_ROAD)]
    scene = _make_mock_scene(segments, scene_config)
    rng = random.Random(42)

    # Act
    populate_lights(scene, scene_config, rng)

    # Assert — road segments forwarded to streetlight placer
    call_args = mock_streetlights.call_args[0]
    assert call_args[0] is segments


@mock.patch("streets_at_night.placement.scene_builder.place_streetlights")
@mock.patch("streets_at_night.placement.scene_builder.place_cars")
@mock.patch("streets_at_night.placement.scene_builder.place_commercial_lights")
def test_populate_lights_uses_independent_child_rngs(
    mock_commercial, mock_cars, mock_streetlights, scene_config
):
    # Arrange — capture the RNG passed to each placer
    captured_rngs = []
    mock_streetlights.side_effect = lambda segs, cfg, rng: captured_rngs.append(rng) or []
    mock_cars.side_effect = lambda segs, cfg, rng: captured_rngs.append(rng) or ([], [], None)
    mock_commercial.side_effect = lambda zones, cfg, rng: captured_rngs.append(rng) or []
    scene = _make_mock_scene([], scene_config)
    rng = random.Random(42)

    # Act
    populate_lights(scene, scene_config, rng)

    # Assert — each placer gets a distinct RNG object (child RNG, not the master)
    assert len(captured_rngs) == 3
    assert len(set(id(r) for r in captured_rngs)) == 3
