"""Lights on the open ground of commercial properties.

Most properties with a building get a parking lot beside it, sized to the
building and with its own lamp color, brightness, pole height and spacing.
What is left of the ground stays dark, gets a few scattered yard lights, or
gets a line of lights along a driveway.
"""

import random
import typing as t

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry

from ..config.schema import CommercialLightConfig
from ..models.color_pool import ColorPool
from ..models.commercial import create_parking_lot_light
from ..models.light_source import LightSource
from ..models.zones import Property

# Lot sizes in m2, whatever the building's size asks for.
_LOT_AREA_M2: t.Tuple[float, float] = (600.0, 40_000.0)
# Ground smaller than this is no lot; below this share of its size, other sides go first.
_MIN_LOT_M2: float = 400.0
_MIN_LOT_SHARE: float = 0.3
# Mapped aisles outweigh the road side (1 to -1) and the random part (up to 0.8).
_AISLE_PULL: float = 3.0
_LOT_DEPTH_M: t.Tuple[float, float] = (18.0, 150.0)
# Only lots up to this size can have their poles around the edge.
_MAX_RING_LOT_M2: float = 6000.0
# Edge poles stand closer together than poles in a grid, and this far in.
_RING_SPACING: float = 0.6
_RING_INSET_M: float = 2.0
# Leftover ground is picked for in parts of at most this size.
_MAX_PART_M2: float = 30_000.0
_MIN_PART_M2: float = 1500.0
_LOT_MARGIN_M: float = 10.0
# Yard lights: how far each strays from an even grid, and the share left out.
_YARD_STRAY: float = 0.35
_YARD_GAPS: float = 0.25
_DRIVEWAY_OFFSET_M: float = 4.0


def place_property_lights(
    property_: Property, config: CommercialLightConfig, rng: random.Random, pool: ColorPool
) -> t.List[LightSource]:
    """Light one property: its lot, if it gets one, then the leftover ground.

    Args:
        property_ (Property): The property.
        config (CommercialLightConfig): ``parking_*`` settings.
        rng (random.Random): Seeded RNG.
        pool (ColorPool): Lamp colors.

    Returns:
        list[LightSource]: Pole lights.
    """
    ground = shapely.union_all(property_.ground)
    lights: t.List[LightSource] = []
    if property_.buildings and rng.random() < config.parking_share:
        lot, turn = _choose_lot(property_, ground, config, rng)
        if lot is not None:
            lights.extend(_light_lot(lot, turn, config, rng, pool))
            ground = ground.difference(lot.buffer(_LOT_MARGIN_M))
    for part in split_ground(ground):
        lights.extend(_light_leftover(part, property_.driveways, config, rng, pool))
    return lights


# ---------------------------------------------------------------------------
# Parking lots
# ---------------------------------------------------------------------------


def _choose_lot(
    property_: Property, ground: BaseGeometry, config: CommercialLightConfig, rng: random.Random
) -> t.Tuple[t.Optional[Polygon], np.ndarray]:
    """Find room for a lot beside the building, most likely toward the road.

    Mapped parking aisles pull the lot to their side. A side with too little
    room beyond the building may use the bend of an L-shaped one, and if no
    side has room for most of the lot, the roomiest gets a smaller one.

    Returns:
        tuple: The lot in ENU meters (None if there is no room on any side),
        and the 2x2 matrix that turns ENU points into the building's axes.
    """
    turn = _get_turn(max(property_.buildings, key=lambda b: b.area))
    around = _turn_geometry(shapely.union_all(property_.buildings), turn)
    local_ground = _turn_geometry(ground, turn)
    aisles = shapely.union_all([_turn_geometry(line, turn) for line in property_.aisles])
    x0, y0, x1, y1 = around.bounds
    scale = rng.uniform(config.parking_lot_size_min, config.parking_lot_size_max)
    size = float(np.clip(around.area * scale, *_LOT_AREA_M2))

    road = np.array(property_.road_direction or (0.0, 0.0)) @ turn.T
    options = []
    for side in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        wall = (y1 - y0) if side[0] else (x1 - x0)
        depth = float(np.clip(size / (wall * rng.uniform(1.0, 1.4)), *_LOT_DEPTH_M))
        half = size / depth / 2.0
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        # Beyond the building, and the same box started from the building's middle.
        lot_box, deep_box = (shapely.box(*{
            (1, 0): (east, cy - half, x1 + depth, cy + half),
            (-1, 0): (x0 - depth, cy - half, west, cy + half),
            (0, 1): (cx - half, north, cx + half, y1 + depth),
            (0, -1): (cx - half, y0 - depth, cx + half, south),
        }[side]) for east, west, north, south in ((x1, x0, y1, y0), (cx, cx, cy, cy)))
        aisle_share = aisles.intersection(lot_box).length / aisles.length if aisles.length else 0.0
        score = float(np.dot(side, road)) + _AISLE_PULL * aisle_share + rng.uniform(0.0, 0.8)
        options.append((score, lot_box, deep_box))

    options.sort(key=lambda option: -option[0])
    roomiest = None
    for lot_box in [option[1] for option in options] + [option[2] for option in options]:
        lot = _get_largest_polygon(local_ground.intersection(lot_box))
        if lot is None or lot.area < _MIN_LOT_M2:
            continue
        if lot.area >= _MIN_LOT_SHARE * size:
            return _turn_geometry(lot, turn.T), turn
        if roomiest is None or lot.area > roomiest.area:
            roomiest = lot
    return (None if roomiest is None else _turn_geometry(roomiest, turn.T)), turn


def _light_lot(
    lot: Polygon, turn: np.ndarray, config: CommercialLightConfig, rng: random.Random,
    pool: ColorPool,
) -> t.List[LightSource]:
    """Put one kind of pole on a lot: a grid along the building's axes, or a ring."""
    spacing = _pick_spacing(config, rng)
    is_ring = rng.random() < config.parking_ring_share and lot.area <= _MAX_RING_LOT_M2
    points = _get_ring_points(lot, _RING_SPACING * spacing) if is_ring else np.zeros((0, 2))
    if not len(points):
        points = _get_grid_points(lot, turn, spacing)
    return _create_poles(points, config, rng, pool)


def _get_grid_points(lot: Polygon, turn: np.ndarray, spacing: float) -> np.ndarray:
    """Evenly divide a lot into cells close to the spacing, with a pole in each."""
    local = _turn_geometry(lot, turn)
    x0, y0, x1, y1 = local.bounds
    columns = max(1, round((x1 - x0) / spacing))
    rows = max(1, round((y1 - y0) / spacing))
    xs = x0 + (np.arange(columns) + 0.5) * (x1 - x0) / columns
    ys = y0 + (np.arange(rows) + 0.5) * (y1 - y0) / rows
    points = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
    points = points[shapely.contains_xy(local, points[:, 0], points[:, 1])]
    if not len(points):  # a lot too narrow or bent for its own grid
        points = shapely.get_coordinates(local.point_on_surface())
    return points @ turn


def _get_ring_points(lot: Polygon, spacing: float) -> np.ndarray:
    """Points just inside a lot's edge, evenly spaced; none if it is too narrow."""
    inner = _get_largest_polygon(lot.buffer(-_RING_INSET_M))
    if inner is None:
        return np.zeros((0, 2))
    ring = inner.exterior
    count = max(3, round(ring.length / spacing))
    stops = np.arange(count) * ring.length / count
    return shapely.get_coordinates(shapely.line_interpolate_point(ring, stops))


# ---------------------------------------------------------------------------
# Leftover ground
# ---------------------------------------------------------------------------


def split_ground(ground: BaseGeometry) -> t.List[Polygon]:
    """Cut ground into parts small enough to be somebody's yard or field.

    Args:
        ground (BaseGeometry): Any area.

    Returns:
        list[Polygon]: Parts of at most ``_MAX_PART_M2``; scraps are dropped.
    """
    parts: t.List[Polygon] = []
    waiting = list(shapely.get_parts(ground))
    while waiting:
        part = waiting.pop()
        if part.geom_type != "Polygon" or part.area < _MIN_PART_M2:
            continue
        if part.area <= _MAX_PART_M2:
            parts.append(part)
            continue
        turn = _get_turn(part)
        local = _turn_geometry(part, turn)
        x0, y0, x1, y1 = local.bounds
        if x1 - x0 >= y1 - y0:
            middle = (x0 + x1) / 2.0
            halves = ((x0, y0, middle, y1), (middle, y0, x1, y1))
        else:
            middle = (y0 + y1) / 2.0
            halves = ((x0, y0, x1, middle), (x0, middle, x1, y1))
        for half in halves:
            cut = local.intersection(shapely.box(*half))
            waiting.extend(shapely.get_parts(_turn_geometry(cut, turn.T)))
    return parts


def _light_leftover(
    part: Polygon, driveways: t.List[LineString], config: CommercialLightConfig,
    rng: random.Random, pool: ColorPool,
) -> t.List[LightSource]:
    """Pick what one part of the leftover ground is, and light it."""
    weights = (
        config.parking_leftover_dark, config.parking_leftover_yard,
        config.parking_leftover_driveway,
    )
    if sum(weights) <= 0.0:
        return []
    kind = rng.choices(("dark", "yard", "driveway"), weights)[0]
    if kind == "yard":
        return _create_poles(_get_yard_points(part, config, rng), config, rng, pool)
    if kind == "driveway":
        return _create_poles(
            _get_driveway_points(part, driveways, _pick_spacing(config, rng)), config, rng, pool)
    return []


def _get_yard_points(
    part: Polygon, config: CommercialLightConfig, rng: random.Random
) -> np.ndarray:
    """A few points, about a yard spacing apart but in no pattern."""
    spacing = max(1.0, rng.uniform(config.parking_yard_spacing_min, config.parking_yard_spacing_max))
    x0, y0, x1, y1 = part.bounds
    phase_x, phase_y = rng.random(), rng.random()
    points = []
    for x in np.arange(x0 - phase_x * spacing, x1 + spacing, spacing):
        for y in np.arange(y0 - phase_y * spacing, y1 + spacing, spacing):
            stray = [rng.uniform(-_YARD_STRAY, _YARD_STRAY) * spacing for _ in range(2)]
            if rng.random() >= _YARD_GAPS:
                points.append((x + stray[0], y + stray[1]))
    found = np.array(points).reshape(-1, 2)
    return found[shapely.contains_xy(part, found[:, 0], found[:, 1])]


def _get_driveway_points(
    part: Polygon, driveways: t.List[LineString], spacing: float
) -> np.ndarray:
    """Points along one side of every driveway stretch that crosses a part."""
    points = []
    for driveway in driveways:
        for line in shapely.get_parts(driveway.intersection(part)):
            if line.geom_type != "LineString" or line.length < spacing / 2.0:
                continue
            count = max(1, round(line.length / spacing))
            stops = (np.arange(count) + 0.5) * line.length / count
            at = shapely.get_coordinates(shapely.line_interpolate_point(line, stops))
            ahead = shapely.get_coordinates(
                shapely.line_interpolate_point(line, np.minimum(stops + 1.0, line.length)))
            along = ahead - at
            along /= np.maximum(np.hypot(along[:, 0], along[:, 1]), 1e-9)[:, None]
            points.append(at + _DRIVEWAY_OFFSET_M * np.column_stack([along[:, 1], -along[:, 0]]))
    return np.concatenate(points) if points else np.zeros((0, 2))


# ---------------------------------------------------------------------------
# Shared
# ---------------------------------------------------------------------------


def _pick_spacing(config: CommercialLightConfig, rng: random.Random) -> float:
    """One pole spacing from the configured range, at least 1 m."""
    return max(1.0, rng.uniform(config.parking_grid_spacing_min, config.parking_grid_spacing_max))


def _create_poles(
    points: np.ndarray, config: CommercialLightConfig, rng: random.Random, pool: ColorPool
) -> t.List[LightSource]:
    """Stand one kind of pole on every point: same color, height and brightness."""
    color = pool.pick()
    height = rng.uniform(config.parking_height_min, config.parking_height_max)
    brightness = rng.uniform(config.parking_brightness_min, config.parking_brightness_max)
    return [
        create_parking_lot_light(
            np.array([x, y, height]), config, rng, color=color, brightness=brightness)
        for x, y in points
    ]


def _get_turn(polygon: Polygon) -> np.ndarray:
    """2x2 matrix that turns ENU points so the polygon's longest side runs along x."""
    with np.errstate(all="ignore"):  # it divides by zero on the way to a right answer
        corners = shapely.get_coordinates(shapely.minimum_rotated_rectangle(polygon))
    sides = np.diff(corners[:3], axis=0)
    longest = sides[np.argmax(np.hypot(sides[:, 0], sides[:, 1]))]
    c, s = longest / np.hypot(*longest)
    return np.array([[c, s], [-s, c]])


def _turn_geometry(geometry: BaseGeometry, turn: np.ndarray) -> BaseGeometry:
    """Apply a 2x2 matrix to every point of a geometry."""
    (a, b), (c, d) = turn

    def apply(points: np.ndarray) -> np.ndarray:
        # Not a matrix product: that can round a ring's equal first and last point differently.
        x, y = points[:, 0], points[:, 1]
        return np.column_stack([a * x + b * y, c * x + d * y])

    return shapely.transform(geometry, apply)


def _get_largest_polygon(geometry: BaseGeometry) -> t.Optional[Polygon]:
    """The biggest polygon in a geometry, or None if it has none."""
    polygons = [p for p in shapely.get_parts(geometry) if p.geom_type == "Polygon" and p.area > 0]
    return max(polygons, key=lambda p: p.area, default=None)
