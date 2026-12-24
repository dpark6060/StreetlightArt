"""CarLightPair — a car's two point lights plus one directional headlight cone.

Each car is two point lights (offset perpendicular to travel, resolved to
headlight or taillight color at render time) plus a third illumination-only
``LightSource`` carrying a ``DirectionalConeIllumination`` cast forward along
the travel bearing. The cone is a world-space fact, so it is camera-independent
and keeps its headlight color/brightness even when the car shows taillights.
"""

import math
import random
import typing as t

import numpy as np

from .color_pool import ColorPool
from .illumination import ConeIllumination, DirectionalConeIllumination
from .light_source import LightSource
from ..config.schema import CarConfig


# Placeholder color for unresolved lights (replaced on resolve_facing call)
_PLACEHOLDER_COLOR: t.Tuple[int, int, int] = (255, 255, 255)

# Car light physical constants
CAR_LIGHT_SIZE_M: float = 0.15

# A car seen from the side shows little of its lamps. They dim below this cosine
# of the angle between where the car drives and where the camera is, to nothing
# side on. Shared with gpu/shaders/city_cars.wgsl.
SIDE_ON_COSINE: float = 0.15


def get_facing(
    direction: np.ndarray, car_xy: np.ndarray, camera_xy: np.ndarray
) -> t.Tuple[np.ndarray, np.ndarray]:
    """Which lamps each car shows a camera, and how much of them.

    Args:
        direction (np.ndarray): (N, 2) unit vectors the cars drive along.
        car_xy (np.ndarray): (N, 2) car centers.
        camera_xy (np.ndarray): (2,) camera position.

    Returns:
        tuple[np.ndarray, np.ndarray]: (N,) True where headlights show, else
        taillights; (N,) share of the lamps' brightness, 0 to 1.
    """
    to_camera = camera_xy - car_xy
    distance = np.maximum(np.linalg.norm(to_camera, axis=1), 1e-6)
    cosine = (direction * to_camera).sum(axis=1) / distance
    ramp = np.clip(np.abs(cosine) / SIDE_ON_COSINE, 0.0, 1.0)
    return cosine > 0.0, ramp * ramp * (3.0 - 2.0 * ramp)


class CarLightPair:
    """A car's two point lights plus one forward-facing headlight cone.

    Stores absolute travel bearing so headlight vs taillight assignment
    can be deferred to render time via ``resolve_facing()``. This keeps
    placement valid when the camera moves during preview.

    The two point-light positions are offset perpendicular to the travel
    direction to approximate the separation between the two headlights (or
    taillights). A third, illumination-only ``LightSource`` at the car center
    carries the directional headlight-cone ground pool.

    Attributes:
        road: Index in Scene.road_segments of the road the car is on, set by
            the car placer; -1 for a car placed on its own. On a bridge the
            car stands on that road's deck.
    """

    def __init__(
        self,
        position: np.ndarray,
        travel_bearing: float,
        config: CarConfig,
        rng: random.Random,
        headlight_pool: t.Optional[ColorPool] = None,
        taillight_pool: t.Optional[ColorPool] = None,
    ) -> None:
        """Initialize a CarLightPair at a road position.

        Args:
            position (np.ndarray): 3-element (x, y, z) center position on
                the road in ENU meters.
            travel_bearing (float): Absolute travel direction in radians.
                0 = East, pi/2 = North. NOT camera-relative.
            config (CarConfig): Car light configuration providing headlight
                and taillight color pools and separation range.
            rng (random.Random): Seeded RNG for separation sampling.
            headlight_pool (ColorPool, optional): Pre-built headlight color
                pool. If None, one is created from config.headlight_colors.
                Pass a shared instance when placing many cars to avoid
                re-parsing the palette per car.
            taillight_pool (ColorPool, optional): Pre-built taillight color
                pool. If None, one is created from config.taillight_colors.
        """
        self.travel_bearing = travel_bearing
        self.road = -1
        self._center = np.array(position[:2], dtype=np.float64)
        self._rng = rng
        self._config = config
        headlight_pool = headlight_pool if headlight_pool is not None else ColorPool(config.headlight_colors.colors, rng)
        taillight_pool = taillight_pool if taillight_pool is not None else ColorPool(config.taillight_colors.colors, rng)
        self._headlight_color = headlight_pool.pick()
        self._headlight_brightness = rng.uniform(config.headlight_brightness_min, config.headlight_brightness_max)
        self._taillight_color = taillight_pool.pick()
        self._taillight_brightness = rng.uniform(config.taillight_brightness_min, config.taillight_brightness_max)
        self._lights = self._create_lights(
            position,
            travel_bearing,
            rng,
            config.separation_min,
            config.separation_max,
        )
        self._cone_light = self._make_cone_light(position)
        self._apply_cone_properties()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def resolve_facing(self, camera_position: np.ndarray) -> None:
        """Update light colors and intensities for where the camera is.

        A car driving toward the camera shows its headlights and one driving
        away its taillights, dimming to nothing as it turns side on.

        Args:
            camera_position (np.ndarray): 3-element camera position in ENU space.
        """
        direction = self._get_travel_direction()[None, :2]
        shows_headlights, share = get_facing(direction, self._center[None], camera_position[:2])
        if shows_headlights[0]:
            self._apply_headlight_properties(float(share[0]))
        else:
            self._apply_taillight_properties(float(share[0]))

        # The headlight cone is a world-space fact, independent of the camera,
        # so it is refreshed unconditionally (receding cars still cast it).
        self._apply_cone_properties()

    @property
    def center(self) -> np.ndarray:
        """(2,) ENU position of the car's center."""
        return self._center

    @property
    def separation(self) -> float:
        """Distance between the car's two lamps in meters."""
        return self._separation

    @property
    def headlight_color(self) -> t.Tuple[int, int, int]:
        """The car's sampled headlight color (sRGB 0-255)."""
        return self._headlight_color

    @property
    def headlight_brightness(self) -> float:
        """The car's sampled headlight brightness."""
        return self._headlight_brightness

    @property
    def taillight_color(self) -> t.Tuple[int, int, int]:
        """The car's sampled taillight color (sRGB 0-255)."""
        return self._taillight_color

    @property
    def taillight_brightness(self) -> float:
        """The car's sampled taillight brightness."""
        return self._taillight_brightness

    def get_lights(self) -> t.List[LightSource]:
        """Return the LightSource instances for this car.

        Returns:
            List[LightSource]: Always exactly three lights — the two point
                lights plus the illumination-only headlight-cone carrier.
        """
        return [*self._lights, self._cone_light]

    # ------------------------------------------------------------------
    # Private init helpers
    # ------------------------------------------------------------------

    def _create_lights(
        self,
        position: np.ndarray,
        travel_bearing: float,
        rng: random.Random,
        separation_min: float,
        separation_max: float,
    ) -> t.Tuple[LightSource, LightSource]:
        """Create two LightSource instances offset perpendicular to travel.

        Args:
            position (np.ndarray): Road center position in ENU meters.
            travel_bearing (float): Travel direction in radians.
            rng (random.Random): RNG for separation sampling.
            separation_min (float): Minimum light separation in meters.
            separation_max (float): Maximum light separation in meters.

        Returns:
            Tuple[LightSource, LightSource]: Left and right light positions.
        """
        separation = rng.uniform(separation_min, separation_max)
        self._separation = separation
        left_pos, right_pos = self._compute_light_positions(
            position, travel_bearing, separation
        )
        left_light = self._make_placeholder_light(left_pos)
        right_light = self._make_placeholder_light(right_pos)
        return left_light, right_light

    @staticmethod
    def _compute_light_positions(
        center: np.ndarray,
        bearing: float,
        separation: float,
    ) -> t.Tuple[np.ndarray, np.ndarray]:
        """Compute left and right light positions perpendicular to travel.

        Args:
            center (np.ndarray): Road center position.
            bearing (float): Travel direction in radians.
            separation (float): Total width between the two lights in meters.

        Returns:
            Tuple[np.ndarray, np.ndarray]: Left and right positions.
        """
        # Perpendicular direction is bearing rotated 90 degrees
        perp_x = -math.sin(bearing)
        perp_y = math.cos(bearing)
        perp = np.array([perp_x, perp_y, 0.0])
        half = separation / 2.0
        left_pos = center + perp * half
        right_pos = center - perp * half
        return left_pos, right_pos

    def _make_cone_light(self, position: np.ndarray) -> LightSource:
        """Create the illumination-only headlight-cone carrier at the car center.

        Args:
            position (np.ndarray): 3-element (x, y, z) car center in ENU meters.

        Returns:
            LightSource: A core-less carrier holding the headlight color and
                brightness; its DirectionalConeIllumination is set by
                _apply_cone_properties.
        """
        return LightSource(
            position=position.copy(),
            color=self._headlight_color,
            brightness=self._headlight_brightness,
            size=0.0,
            glow_radius=0.0,
            illumination_intensity=0.0,
            illumination=None,
            emits_core=False,
        )

    @staticmethod
    def _make_placeholder_light(position: np.ndarray) -> LightSource:
        """Create a LightSource with placeholder values at a given position.

        Args:
            position (np.ndarray): 3-element ENU position.

        Returns:
            LightSource: Placeholder light — color and intensity are
                replaced when resolve_facing() is called.
        """
        return LightSource(
            position=position,
            color=_PLACEHOLDER_COLOR,
            brightness=0.0,
            size=CAR_LIGHT_SIZE_M,
            glow_radius=0.0,
            illumination_intensity=0.0,
            illumination=None,
        )

    # ------------------------------------------------------------------
    # Private resolve helpers
    # ------------------------------------------------------------------

    def _get_travel_direction(self) -> np.ndarray:
        """Compute travel direction unit vector from the stored bearing.

        Returns:
            np.ndarray: 3-element unit vector in ENU space.
        """
        travel_x = math.cos(self.travel_bearing)
        travel_y = math.sin(self.travel_bearing)
        return np.array([travel_x, travel_y, 0.0])

    def _apply_cone_properties(self) -> None:
        """Refresh the cone carrier from config so devmode edits apply live."""
        cfg = self._config
        direction = (math.cos(self.travel_bearing), math.sin(self.travel_bearing))
        self._cone_light.illumination_intensity = cfg.headlight_illumination_intensity
        self._cone_light.illumination = DirectionalConeIllumination(
            direction=direction,
            length=cfg.headlight_beam_length,
            beam_angle_deg=cfg.headlight_beam_angle_deg,
            falloff=cfg.headlight_illumination_falloff,
            inner_fraction=cfg.headlight_illumination_inner_fraction,
        )

    def _apply_headlight_properties(self, share: float) -> None:
        """Set both point lights to a share of the pre-sampled headlight brightness.

        The point lights no longer carry a ground pool in headlight mode — the
        cone carrier owns it — so their illumination model is cleared to None.
        """
        for light in self._lights:
            light.color = self._headlight_color
            light.brightness = self._headlight_brightness * share
            light.glow_radius = self._config.headlight_glow_radius
            light.illumination_intensity = self._config.headlight_illumination_intensity
            light.illumination = None

    def _apply_taillight_properties(self, share: float) -> None:
        """Set both lights to a share of the pre-sampled taillight brightness."""
        for light in self._lights:
            light.color = self._taillight_color
            light.brightness = self._taillight_brightness * share
            light.glow_radius = self._config.taillight_glow_radius
            light.illumination_intensity = self._config.taillight_illumination_intensity
            light.illumination = ConeIllumination(
                self._config.taillight_illumination_radius,
                self._config.taillight_illumination_falloff,
                self._config.taillight_illumination_inner_fraction,
            )
