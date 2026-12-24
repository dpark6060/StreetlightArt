"""Commercial light placement: signs, storefronts, parking lots, and wall lights."""

import random
import typing as t
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import Polygon

from ..config.schema import CommercialLightConfig, LightConfig
from ..models.building import Building
from ..models.color_pool import ColorPool
from ..models.commercial import (
    create_parking_lot_light,
    create_sign_light,
    create_storefront_light,
    create_wall_light,
)
from ..models.light_source import LightSource
from ..models.zones import CommercialZone
from .parking_placer import place_property_lights

# Kinds in the commercial class that have no lit outside wall.
_UNLIT_KINDS: t.FrozenSet[str] = frozenset({
    "roof", "carport", "parking", "garage", "garages", "shed", "ruins", "construction",
    "greenhouse", "storage_tank", "silo",
})
# How far a fixture sticks out, so its own wall doesn't hide it.
WALL_LIGHT_OFFSET_M: float = 0.3
# Corners and jogs smaller than this don't break a wall in two.
_WALL_SIMPLIFY_M: float = 1.0


@dataclass
class CommercialColorPools:
    """Shared color pools for one commercial light placement run.

    Built once per call to place_commercial_lights and threaded through every
    zone and footprint so each pool's palette is parsed only once, rather
    than once per light.
    """

    sign: ColorPool
    storefront: ColorPool
    parking: ColorPool


def place_commercial_lights(
    commercial_zones: t.List[CommercialZone],
    config: LightConfig,
    rng: random.Random,
) -> t.List[LightSource]:
    """Place sign, storefront, and parking lot lights across all commercial zones.

    For each zone, sign lights are placed at midpoints of building footprint
    edges, storefront lights are placed along each building's longest edge, and
    parking lot lights are placed in a grid within each parking area, or per
    property when ``parking_by_property`` is on.

    Args:
        commercial_zones (List[CommercialZone]): Zones to populate with lights.
        config (LightConfig): Top-level light configuration.
        rng (random.Random): Seeded RNG for reproducible placement.

    Returns:
        List[LightSource]: All generated commercial light sources.
    """
    pools = CommercialColorPools(
        sign=ColorPool(config.commercial.sign_colors.colors, rng),
        storefront=ColorPool(config.commercial.storefront_colors.colors, rng),
        parking=ColorPool(config.commercial.parking_colors.colors, rng),
    )
    lights: t.List[LightSource] = []
    for zone in commercial_zones:
        lights.extend(_place_zone_lights(zone, config, rng, pools))
    return lights


def _place_zone_lights(
    zone: CommercialZone,
    config: LightConfig,
    rng: random.Random,
    pools: CommercialColorPools,
) -> t.List[LightSource]:
    """Place all light types for a single commercial zone.

    Args:
        zone (CommercialZone): The zone to process.
        config (LightConfig): Top-level light configuration.
        rng (random.Random): Seeded RNG.
        pools (CommercialColorPools): Shared color pools for this run.

    Returns:
        List[LightSource]: Lights generated for this zone.
    """
    lights: t.List[LightSource] = []
    lights.extend(_place_building_lights(zone.building_footprints, config, rng, pools))
    if config.commercial.parking_by_property:
        for property_ in zone.properties:
            lights.extend(place_property_lights(property_, config.commercial, rng, pools.parking))
    else:
        lights.extend(_place_parking_lights(zone.parking_areas, config, rng, pools))
    return lights


def _place_building_lights(
    footprints: t.List[Polygon],
    config: LightConfig,
    rng: random.Random,
    pools: CommercialColorPools,
) -> t.List[LightSource]:
    """Place sign and storefront lights across all building footprints.

    Args:
        footprints (List[Polygon]): Building footprint polygons in ENU metres.
        config (LightConfig): Top-level light configuration.
        rng (random.Random): Seeded RNG.
        pools (CommercialColorPools): Shared color pools for this run.

    Returns:
        List[LightSource]: Sign and storefront lights.
    """
    lights: t.List[LightSource] = []
    for footprint in footprints:
        lights.extend(_place_footprint_lights(footprint, config, rng, pools))
    return lights


def _place_footprint_lights(
    footprint: Polygon,
    config: LightConfig,
    rng: random.Random,
    pools: CommercialColorPools,
) -> t.List[LightSource]:
    """Place sign and storefront lights for a single building footprint.

    Sign lights are placed at midpoints of all qualifying edges. Storefront
    lights are placed along the building's longest edge.

    Args:
        footprint (Polygon): A building footprint polygon in ENU metres.
        config (LightConfig): Top-level light configuration.
        rng (random.Random): Seeded RNG.
        pools (CommercialColorPools): Shared color pools for this run.

    Returns:
        List[LightSource]: Lights for this footprint.
    """
    lights: t.List[LightSource] = []
    edges = _get_exterior_edges(footprint)
    lights.extend(_place_sign_lights(edges, config, rng, pool=pools.sign))
    lights.extend(_place_storefront_lights_on_longest_edge(edges, config, rng, pools.storefront))
    return lights


def _place_parking_lights(
    parking_areas: t.List[Polygon],
    config: LightConfig,
    rng: random.Random,
    pools: CommercialColorPools,
) -> t.List[LightSource]:
    """Place parking lot pole lights in a grid within each parking polygon.

    Args:
        parking_areas (List[Polygon]): Parking area polygons in ENU metres.
        config (LightConfig): Top-level light configuration.
        rng (random.Random): Seeded RNG.
        pools (CommercialColorPools): Shared color pools for this run.

    Returns:
        List[LightSource]: Parking lot lights.
    """
    lights: t.List[LightSource] = []
    for area in parking_areas:
        lights.extend(place_parking_grid(area, config, rng, pools.parking))
    return lights


def _get_exterior_edges(
    footprint: Polygon,
) -> t.List[t.Tuple[t.Tuple[float, float], t.Tuple[float, float]]]:
    """Extract consecutive coordinate pairs from a polygon's exterior ring.

    Args:
        footprint (Polygon): Building footprint polygon.

    Returns:
        List[Tuple[Tuple[float, float], Tuple[float, float]]]: List of
            (start, end) coordinate pairs for each exterior edge.
    """
    coords = list(footprint.exterior.coords)
    return [(coords[i], coords[i + 1]) for i in range(len(coords) - 1)]


def _get_edge_length(
    start: t.Tuple[float, float],
    end: t.Tuple[float, float],
) -> float:
    """Compute the Euclidean length of an edge in metres.

    Args:
        start (Tuple[float, float]): Edge start (x, y) in ENU metres.
        end (Tuple[float, float]): Edge end (x, y) in ENU metres.

    Returns:
        float: Edge length in metres.
    """
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    return (dx * dx + dy * dy) ** 0.5


def _get_edge_midpoint(
    start: t.Tuple[float, float],
    end: t.Tuple[float, float],
) -> np.ndarray:
    """Compute the midpoint of an edge as a 3D ENU position at z=0.

    Args:
        start (Tuple[float, float]): Edge start (x, y) in ENU metres.
        end (Tuple[float, float]): Edge end (x, y) in ENU metres.

    Returns:
        np.ndarray: 3-element (x, y, z) midpoint array.
    """
    mx = (start[0] + end[0]) / 2.0
    my = (start[1] + end[1]) / 2.0
    return np.array([mx, my, 0.0])


def _place_sign_lights(
    edges: t.List[t.Tuple[t.Tuple[float, float], t.Tuple[float, float]]],
    config: LightConfig,
    rng: random.Random,
    min_length_m: float = 5.0,
    pool: t.Optional[ColorPool] = None,
) -> t.List[LightSource]:
    """Place a sign light at the midpoint of each sufficiently long edge.

    Only edges longer than min_length_m receive a sign light.

    Args:
        edges (List[Tuple]): Exterior edge coordinate pairs.
        config (LightConfig): Top-level light configuration.
        rng (random.Random): Seeded RNG.
        min_length_m (float): Minimum edge length in metres to place a sign.
            Defaults to 5.0.
        pool (ColorPool, optional): Shared sign color pool. If None, each
            sign light factory call builds its own from config.commercial.

    Returns:
        List[LightSource]: One sign light per qualifying edge.
    """
    lights: t.List[LightSource] = []
    for start, end in edges:
        if _get_edge_length(start, end) <= min_length_m:
            continue
        position = _get_edge_midpoint(start, end)
        lights.append(create_sign_light(position, config.commercial, rng, pool))
    return lights


def _place_storefront_lights_on_longest_edge(
    edges: t.List[t.Tuple[t.Tuple[float, float], t.Tuple[float, float]]],
    config: LightConfig,
    rng: random.Random,
    pool: t.Optional[ColorPool] = None,
) -> t.List[LightSource]:
    """Place storefront lights at regular intervals along the longest edge.

    Spacing is drawn randomly from the configured storefront spacing range.

    Args:
        edges (List[Tuple]): Exterior edge coordinate pairs.
        config (LightConfig): Top-level light configuration.
        rng (random.Random): Seeded RNG.
        pool (ColorPool, optional): Shared storefront color pool. If None,
            each storefront light factory call builds its own.

    Returns:
        List[LightSource]: Storefront lights along the longest edge.
    """
    if not edges:
        return []

    longest = max(edges, key=lambda e: _get_edge_length(e[0], e[1]))
    return _place_lights_along_edge(longest, config, rng, pool)


def _place_lights_along_edge(
    edge: t.Tuple[t.Tuple[float, float], t.Tuple[float, float]],
    config: LightConfig,
    rng: random.Random,
    pool: t.Optional[ColorPool] = None,
) -> t.List[LightSource]:
    """Place storefront lights at evenly-spaced intervals along an edge.

    Spacing is drawn once per edge from the commercial storefront spacing range.

    Args:
        edge (Tuple): (start, end) coordinate pair for the edge.
        config (LightConfig): Top-level light configuration.
        rng (random.Random): Seeded RNG.
        pool (ColorPool, optional): Shared storefront color pool. If None,
            each storefront light factory call builds its own.

    Returns:
        List[LightSource]: Storefront lights placed along this edge.
    """
    start, end = edge
    length = _get_edge_length(start, end)
    spacing = rng.uniform(
        config.commercial.storefront_spacing_min,
        config.commercial.storefront_spacing_max,
    )

    if length < spacing:
        return []

    dx = (end[0] - start[0]) / length
    dy = (end[1] - start[1]) / length

    lights: t.List[LightSource] = []
    dist = spacing / 2.0
    while dist < length:
        position = np.array([start[0] + dx * dist, start[1] + dy * dist, 0.0])
        lights.append(create_storefront_light(position, config.commercial, rng, pool))
        dist += spacing
    return lights


def place_parking_grid(
    polygon: Polygon,
    config: LightConfig,
    rng: random.Random,
    pool: t.Optional[ColorPool] = None,
    spacing_scale: float = 1.0,
) -> t.List[LightSource]:
    """Place parking lot lights on a regular grid within a polygon.

    Grid spacing is drawn once from the configured range, then multiplied by
    ``spacing_scale`` (values < 1.0 pack the poles more densely). The scaled
    spacing is floored at 1.0m to guard against degenerate grids. Only grid
    points that fall inside the polygon are kept. Each light is placed at a
    random pole height between ``parking_height_min`` and
    ``parking_height_max``. A lot has one kind of lamp, so its color is picked
    once.

    Args:
        polygon (Polygon): Parking area polygon in ENU metres.
        config (LightConfig): Top-level light configuration.
        rng (random.Random): Seeded RNG.
        pool (ColorPool, optional): Shared parking color pool. If None, each
            parking light factory call builds its own.
        spacing_scale (float): Multiplier on the sampled grid spacing. Defaults
            to 1.0. Values below 1.0 pack poles more densely.

    Returns:
        List[LightSource]: Parking lot lights inside the polygon.
    """
    spacing = spacing_scale * rng.uniform(
        config.commercial.parking_grid_spacing_min,
        config.commercial.parking_grid_spacing_max,
    )
    spacing = max(spacing, 1.0)  # guard against degenerate grids
    grid_points = _compute_grid_points(polygon, spacing)
    pool = pool if pool is not None else ColorPool(config.commercial.parking_colors.colors, rng)
    lot_color = pool.pick()
    lights: t.List[LightSource] = []
    for x, y in grid_points:
        height = rng.uniform(
            config.commercial.parking_height_min, config.commercial.parking_height_max
        )
        position = np.array([x, y, height])
        lights.append(create_parking_lot_light(position, config.commercial, rng, color=lot_color))
    return lights


def _compute_grid_points(
    polygon: Polygon,
    spacing: float,
) -> t.List[t.Tuple[float, float]]:
    """Compute grid points inside a polygon at a given spacing.

    Generates candidate x and y coordinates using numpy, then filters to only
    those that fall within the polygon boundary with a single vectorized
    ``shapely.contains_xy`` call over the full meshgrid.

    Args:
        polygon (Polygon): Bounding polygon in ENU metres.
        spacing (float): Grid cell size in metres.

    Returns:
        List[Tuple[float, float]]: (x, y) positions that lie inside the polygon.
    """
    minx, miny, maxx, maxy = polygon.bounds
    xs = np.arange(minx + spacing / 2.0, maxx, spacing)
    ys = np.arange(miny + spacing / 2.0, maxy, spacing)
    xs_grid, ys_grid = np.meshgrid(xs, ys, indexing="ij")
    inside = shapely.contains_xy(polygon, xs_grid.ravel(), ys_grid.ravel())
    return list(zip(xs_grid.ravel()[inside].tolist(), ys_grid.ravel()[inside].tolist()))


def place_wall_lights(
    buildings: t.List[Building], config: CommercialLightConfig, rng: random.Random
) -> t.List[LightSource]:
    """Ring low commercial buildings with evenly spaced wall lights.

    Args:
        buildings (list[Building]): Every building in the scene.
        config (CommercialLightConfig): ``wall_light_*`` settings.
        rng (random.Random): Seeded RNG.

    Returns:
        list[LightSource]: Wall lights of all buildings that have them.
    """
    pool = ColorPool(config.wall_light_colors.colors, rng)
    commercial = [b for b in buildings if b.zone_class == "commercial"]
    footprints = [Polygon(b.footprint) for b in commercial]
    lights: t.List[LightSource] = []
    for building, footprint in zip(commercial, footprints):
        qualifies = (
            building.building_kind not in _UNLIT_KINDS
            and building.height <= config.wall_light_max_building_height
            and footprint.area >= config.wall_light_min_building_area
        )
        if qualifies and rng.random() < config.wall_light_share:
            lights.extend(_place_building_wall_lights(building, footprint, config, rng, pool))
    return _drop_lights_inside(lights, footprints)


def _drop_lights_inside(
    lights: t.List[LightSource], footprints: t.List[Polygon]
) -> t.List[LightSource]:
    """Drop lights that would hang inside a building: the walls attached ones share.

    Args:
        lights (list[LightSource]): Wall lights.
        footprints (list[Polygon]): Footprints of the buildings around them.

    Returns:
        list[LightSource]: The lights standing in the open.
    """
    if not lights:
        return []
    points = shapely.points([light.position[:2] for light in lights])
    inside = np.zeros(len(lights), dtype=bool)
    inside[shapely.STRtree(footprints).query(points, predicate="within")[0]] = True
    return [light for light, hidden in zip(lights, inside) if not hidden]


def _place_building_wall_lights(
    building: Building,
    footprint: Polygon,
    config: CommercialLightConfig,
    rng: random.Random,
    pool: ColorPool,
) -> t.List[LightSource]:
    """Place one building's lights: same lamp, height and spacing on every wall.

    Args:
        building (Building): The building.
        footprint (Polygon): Its footprint.
        config (CommercialLightConfig): ``wall_light_*`` settings.
        rng (random.Random): Seeded RNG.
        pool (ColorPool): Wall light colors.

    Returns:
        list[LightSource]: The building's lights, each just outside its wall.
    """
    color = pool.pick()
    brightness = rng.uniform(config.wall_light_brightness_min, config.wall_light_brightness_max)
    height = rng.uniform(config.wall_light_height_min, config.wall_light_height_max)
    height = min(height, building.height)
    spacing = max(rng.uniform(config.wall_light_spacing_min, config.wall_light_spacing_max), 1.0)

    outline = footprint.simplify(_WALL_SIMPLIFY_M)
    ring = np.asarray(shapely.geometry.polygon.orient(outline).exterior.coords)
    lights: t.List[LightSource] = []
    for start, end in zip(ring[:-1], ring[1:]):
        wall = end - start
        length = float(np.hypot(wall[0], wall[1]))
        count = round(length / spacing)
        if count == 0:
            continue
        # Counterclockwise ring: outside is to the right of travel.
        outward = np.array([wall[1], -wall[0]]) / length
        for i in range(count):
            x, y = start + wall * (i + 0.5) / count + outward * WALL_LIGHT_OFFSET_M
            lights.append(create_wall_light(np.array([x, y, height]), color, brightness, config))
    return lights
