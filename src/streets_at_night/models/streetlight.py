"""FixtureProfile, FixturePool, and StreetLight factory for road-mounted lights."""

import random
import typing as t
from dataclasses import dataclass

import numpy as np

from ..config.schema import FixturePoolEntry, FixtureProfileConfig, StreetLightConfig
from ..utils.colors import kelvin_to_rgb
from .illumination import BeamIllumination
from .light_source import LightSource, LightTag
from .road_types import RoadType


# ---------------------------------------------------------------------------
# FixtureProfile
# ---------------------------------------------------------------------------


@dataclass
class FixtureProfile:
    """Defines the lighting character of an entire road segment.

    All streetlights on a given road segment share the same FixtureProfile.
    Variation happens between segments, not within them.

    Attributes:
        fixture_color: RGB color for every light on this segment.
        height: Pole height in meters.
        brightness: Light intensity scalar in [0, 1].
        glow_radius: Atmospheric glow halo radius in meters.
        beam_angle_deg: Full luminaire cone angle in degrees. The ground pool
            radius and falloff are derived from this plus the pole height.
        illumination_intensity: Ground illumination strength in [0, 1].
        spacing: Distance between consecutive lights in meters.
        side: Where lights are placed — "both", "one", or "alternating".
        pool_index: Index of the pool entry this profile was sampled from
            (-1 when built directly, not picked from a pool).
        bulb_fraction: Bulb cutoff radius as a fraction of the beam radius.
        reflector_falloff: Fade exponent for the reflector band past the bulb cutoff.
        road_stretch: How many times longer pools are along the road (see BeamIllumination).
        at_intersections: Poles stand at intersections and divide each block evenly.
        intersection_boost: Times the ground light of a pole at an intersection.
    """

    fixture_color: t.Tuple[int, int, int]
    height: float
    brightness: float
    glow_radius: float
    beam_angle_deg: float
    illumination_intensity: float
    spacing: float
    side: str
    bulb_fraction: float = 1.0
    reflector_falloff: float = 1.0
    pool_index: int = -1
    road_stretch: float = 1.0
    at_intersections: bool = False
    intersection_boost: float = 1.0


# Core disc radius (m) of every streetlight.
STREETLIGHT_CORE_SIZE_M: float = 0.3


# ---------------------------------------------------------------------------
# FixturePool
# ---------------------------------------------------------------------------


class FixturePool:
    """Weighted collection of FixtureProfileConfigs (or None) for a road type.

    None entries represent segments with no streetlights. The weight of
    a None entry controls how frequently a road type has dark segments.

    Each entry stores a config, not a materialized FixtureProfile. Numeric
    ranges (height, brightness, spacing) are sampled fresh on every pick()
    call, so each road segment gets its own values instead of the whole
    road type collapsing onto a handful of pre-built variants.
    """

    def __init__(
        self,
        entries_with_weights: t.List[t.Tuple[t.Optional[FixtureProfileConfig], float]],
        rng: random.Random,
        color_temp_shift_k: float,
    ) -> None:
        """Initialize a FixturePool with weighted config entries and a seeded RNG.

        Args:
            entries_with_weights (List[Tuple[Optional[FixtureProfileConfig], float]]):
                List of (config, weight) pairs. A None config means no lights.
                Weights are relative and do not need to sum to 1.
            rng (random.Random): Seeded RNG for reproducible selection and
                range sampling.
            color_temp_shift_k (float): City-wide additive Kelvin offset
                applied to every sampled profile's authored color temperature.
        """
        self._rng = rng
        self._color_temp_shift_k = color_temp_shift_k
        self._entries = [e for e, _ in entries_with_weights]
        self._weights = [w for _, w in entries_with_weights]

    def pick(self) -> t.Optional[FixtureProfile]:
        """Pick a config using weighted random selection and sample a profile.

        Returns:
            Optional[FixtureProfile]: A freshly sampled profile, or None if
                this segment should have no streetlights.
        """
        index = self._rng.choices(range(len(self._entries)), weights=self._weights, k=1)[0]
        chosen = self._entries[index]
        if chosen is None:
            return None
        profile = config_to_fixture_profile(chosen, self._rng, self._color_temp_shift_k)
        profile.pool_index = index
        return profile


# ---------------------------------------------------------------------------
# StreetLight factory
# ---------------------------------------------------------------------------


class StreetLight:
    """Factory for creating LightSource objects from a FixtureProfile.

    All StreetLight behavior is captured in FixtureProfile. This class
    provides the static factory method that converts a profile + position
    into a renderer-ready LightSource.
    """

    @staticmethod
    def create_from_profile(
        fixture_profile: FixtureProfile,
        position: np.ndarray,
        road_type: RoadType,
        direction: t.Optional[t.Tuple[float, float]] = None,
        offset: t.Tuple[float, float] = (0.0, 0.0),
    ) -> LightSource:
        """Create a LightSource from a FixtureProfile and world position.

        Args:
            fixture_profile (FixtureProfile): The profile that defines this
                light's visual properties.
            position (np.ndarray): 3-element (x, y, z) ENU position in meters.
                The z component should reflect the pole height.
            road_type (RoadType): The road type this light belongs to.
                Stored for context but does not alter the created LightSource.
            direction (tuple[float, float], optional): Unit direction of the road,
                which the pool stretches along. None is a pole at an intersection:
                a round pool, times the profile's intersection_boost.
            offset (tuple[float, float]): From the pole to the pool's center.

        Returns:
            LightSource: A fully configured light ready for rendering.
        """
        boost = fixture_profile.intersection_boost if direction is None else 1.0
        return LightSource(
            position=position,
            color=fixture_profile.fixture_color,
            brightness=fixture_profile.brightness,
            size=STREETLIGHT_CORE_SIZE_M,
            glow_radius=fixture_profile.glow_radius,
            illumination_intensity=fixture_profile.illumination_intensity * boost,
            illumination=BeamIllumination(
                fixture_profile.beam_angle_deg,
                fixture_profile.bulb_fraction,
                fixture_profile.reflector_falloff,
                direction,
                fixture_profile.road_stretch if direction is not None else 1.0,
                offset,
            ),
            tag=LightTag(
                "streetlight",
                _ROAD_TYPE_TO_CONFIG_ATTR.get(road_type, "residential"),
                fixture_profile.pool_index,
            ),
        )


# ---------------------------------------------------------------------------
# FixturePool factory
# ---------------------------------------------------------------------------

# Maps RoadType to the StreetLightConfig attribute name.
# MINOR falls back to the residential pool since it has no dedicated config entry.
_ROAD_TYPE_TO_CONFIG_ATTR: t.Dict[RoadType, str] = {
    RoadType.HIGHWAY: "highway",
    RoadType.HIGHWAY_RAMP: "highway_ramp",
    RoadType.MAJOR_ROAD: "major_road",
    RoadType.COLLECTOR: "collector",
    RoadType.RESIDENTIAL: "residential",
    RoadType.SERVICE: "service",
    RoadType.MINOR: "residential",
}


def create_fixture_pool(
    road_type: RoadType,
    config: StreetLightConfig,
    rng: random.Random,
) -> FixturePool:
    """Create a fixture pool for the given road type from config.

    Reads the weighted pool entries for the road type from the provided
    StreetLightConfig and wraps their configs (not materialized profiles)
    in a FixturePool. Each entry's height, brightness, and spacing ranges
    are sampled fresh every time the pool is picked from, not once here.
    Entries with no profile (None) become dark-segment slots in the pool.

    MINOR roads use the residential pool since no dedicated config exists.

    Args:
        road_type (RoadType): The road classification.
        config (StreetLightConfig): Streetlight config with pool entries per road type.
        rng (random.Random): Seeded RNG shared for selection and range sampling.

    Returns:
        FixturePool: Pool appropriate for the road type.
    """
    pool_entries = _get_pool_entries_for_road_type(road_type, config)
    entries_with_weights = [(entry.profile, entry.weight) for entry in pool_entries]
    return FixturePool(entries_with_weights, rng, config.color_temp_shift_k)


def _get_pool_entries_for_road_type(
    road_type: RoadType,
    config: StreetLightConfig,
) -> t.List[FixturePoolEntry]:
    """Return the FixturePoolEntry list for the given road type.

    Args:
        road_type (RoadType): The road classification.
        config (StreetLightConfig): Streetlight config to read from.

    Returns:
        List[FixturePoolEntry]: Pool entries for the road type.
    """
    attr = _ROAD_TYPE_TO_CONFIG_ATTR.get(road_type, "residential")
    return getattr(config, attr)


def config_to_fixture_profile(
    cfg: FixtureProfileConfig,
    rng: random.Random,
    color_temp_shift_k: float,
) -> FixtureProfile:
    """Convert a config profile to a runtime FixtureProfile, sampling ranges.

    Height, brightness, and spacing are sampled uniformly from their
    [min, max] ranges defined in the config. The fixture color is resolved
    from its blackbody temperature (plus the city-wide shift) and saturation.

    Args:
        cfg (FixtureProfileConfig): Config profile with range fields.
        rng (random.Random): RNG used to sample range parameters.
        color_temp_shift_k (float): Additive Kelvin offset applied to the
            authored color temperature before conversion to RGB.

    Returns:
        FixtureProfile: Constructed fixture profile with sampled values.
    """
    return FixtureProfile(
        fixture_color=kelvin_to_rgb(cfg.color_temp_k + color_temp_shift_k, cfg.saturation),
        height=rng.uniform(cfg.height_min, cfg.height_max),
        brightness=rng.uniform(cfg.brightness_min, cfg.brightness_max),
        glow_radius=cfg.glow_radius,
        beam_angle_deg=cfg.beam_angle_deg,
        illumination_intensity=cfg.illumination_intensity,
        spacing=rng.uniform(cfg.spacing_min, cfg.spacing_max),
        side=cfg.side,
        bulb_fraction=cfg.bulb_fraction,
        reflector_falloff=cfg.reflector_falloff,
        road_stretch=cfg.road_stretch,
        at_intersections=cfg.at_intersections,
        intersection_boost=cfg.intersection_boost,
    )
