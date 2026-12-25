"""Turn a built Scene into the arrays the city renderer uploads once.

Everything here is static per scene build. The ground is one terrain surface:
the renderer draws the terrain grid and paints it per pixel from a top-down
zone color map (rendered once from the zone triangles here) and from the road
segments, found through a grid of cells. Roads on the ground are never separate
geometry, so nothing can flicker against it; with terrain on, bridges and the
roads climbing to them are decks of their own (deck_buffers). Buildings sit on
the terrain: each one's base is the lowest ground under its footprint. Light
buffers live in gpu_scene and light_table because they change with config edits.
"""

import typing as t
from dataclasses import dataclass

import numpy as np
import shapely

from ..config.schema import SceneConfig
from ..models.road_types import RoadType
from ..models.terrain import Terrain
from ..models.water import Water
from ..rendering.color_space import srgb255_to_linear
from ..rendering.window_table import BuildingKeys
from ..scene.bridge_decks import BridgeDecks, build_bridge_decks
from ..scene.ground_tiles import _get_zone_yard_color
from ..utils.colors import hex_to_rgb
from .deck_buffers import DECK_FLOATS, build_deck_triangles, get_painted_edges
from .mesh_buffers import find_walls, split_meshes

# Zone triangle vertex: map position (2, clip space of the zone map) + linear color (3).
ZONE_FLOATS: int = 5
# Road segment (storage buffer): ends p0.xy p1.xy, half width, linear color.
ROAD_SEGMENT_FLOATS: int = 8
# Roof vertex: pos(3) + color(3) + building centroid(2).
ROOF_FLOATS: int = 8
# Wall record (storage buffer): color+length, building index/edge index,
# centroid xy + base z.
WALL_FLOATS: int = 12

WALL_VERTEX_DTYPE = np.dtype([("pos", "<f4", 3), ("u", "<f4"), ("wall", "<u4")])

# Road lookup grid cell size, and how far past a segment's half width it is still
# listed in a cell: the shader widens far roads to half a pixel, and at the far
# plane of a small window that is up to a few tens of meters.
ROAD_CELL_M: float = 128.0
ROAD_CELL_PADDING_M: float = 48.0

# Walls reach this far below the lowest ground under the footprint, so a slope
# between footprint corners never shows a gap under a wall.
WALL_SINK_M: float = 1.0

# Mesh corners this close to the building's base stand on the ground.
_ON_GROUND_M: float = 0.1

# Zone color map: target texel size, capped by the GPU's default texture limit.
ZONE_TEXEL_M: float = 2.0
MAX_TEXTURE_PX: int = 8192

# Road style config key for each road type (ramps draw in the highway style).
_ROAD_STYLE_KEY: t.Dict[RoadType, str] = {
    RoadType.HIGHWAY: "highway",
    RoadType.HIGHWAY_RAMP: "highway",
    RoadType.MAJOR_ROAD: "major_road",
    RoadType.COLLECTOR: "collector",
    RoadType.RESIDENTIAL: "residential",
    RoadType.SERVICE: "service",
    RoadType.MINOR: "minor",
}


@dataclass
class RoadGrid:
    """A grid of square cells, each listing the road segments that reach it.

    Example: with 128 m cells and origin (-500, -200), the point (0, 0) is in
    column 3, row 1, cell ``1 * cols + 3``; its segments are
    ``items[starts[cell]:starts[cell + 1]]``, in draw order.

    Attributes:
        origin: (x, y) of the grid's south-west corner, in meters.
        cell_size: Cell side in meters.
        rows: Cells along y.
        cols: Cells along x.
        starts: (rows * cols + 1,) uint32 offsets into items.
        items: (K,) uint32 segment indices.
    """

    origin: tuple[float, float]
    cell_size: float
    rows: int
    cols: int
    starts: np.ndarray
    items: np.ndarray


@dataclass
class ZoneMap:
    """Zone and house triangles to render once into a top-down color map.

    Attributes:
        triangles: (3T, ZONE_FLOATS) vertices in draw order; positions are the
            map's clip space (x right, y north, both -1..1).
        box: (x0, y0, x1, y1) world area the map covers, in meters.
        size: (width, height) of the map in texels.
    """

    triangles: np.ndarray
    box: tuple[float, float, float, float]
    size: tuple[int, int]


@dataclass
class CityGeometry:
    """Static per-scene GPU arrays.

    Attributes:
        terrain: The ground the scene sits on.
        ground_color: (3,) linear color of ground outside every zone.
        zones: Zone color map to render.
        roads: (S, ROAD_SEGMENT_FLOATS) road segments in draw order.
        road_grid: Cells listing the segments near them.
        roofs: (R, ROOF_FLOATS) roof triangles.
        wall_vertices: (W,) WALL_VERTEX_DTYPE wall triangles.
        walls: (K, WALL_FLOATS) per-wall records.
        building_points: (B, 3) each building's centroid at its base height.
        building_keys: What the window table needs to know of the same buildings.
        decks: Roads raised off the terrain at bridges; none when [terrain] is off.
        deck_triangles: (D, DECK_FLOATS) triangles of those roads.
        water: The water that reflects, or None while [water] is off.
        water_map: Where it is, 1 on water; None without any.
        water_color: (3,) its linear color.
    """

    terrain: Terrain
    ground_color: np.ndarray
    zones: ZoneMap
    roads: np.ndarray
    road_grid: RoadGrid
    roofs: np.ndarray
    wall_vertices: np.ndarray
    walls: np.ndarray
    building_points: np.ndarray
    building_keys: BuildingKeys
    decks: BridgeDecks
    deck_triangles: np.ndarray
    water: t.Optional[Water]
    water_map: t.Optional[ZoneMap]
    water_color: np.ndarray


def build_city_geometry(
    scene: t.Any, config: SceneConfig, terrain: Terrain, water: t.Optional[Water] = None
) -> CityGeometry:
    """Build every static GPU array for a scene on its terrain.

    Args:
        scene: Built Scene (roads, zones, buildings).
        config (SceneConfig): Working config (colors).
        terrain (Terrain): Ground under the scene.
        water (Water, optional): Water that reflects.

    Returns:
        CityGeometry: The arrays.
    """
    wall_vertices, walls, roofs, points = _buildings(scene.buildings, config, terrain)
    # Flat ground at 0 m has nothing to bridge.
    decks = BridgeDecks({})
    if config.terrain.enabled:
        decks = build_bridge_decks(scene.road_segments, terrain)
    roads = _road_segments(scene.road_segments, config, decks)
    return CityGeometry(
        terrain=terrain,
        decks=decks,
        deck_triangles=_deck_triangles(scene.road_segments, config, decks, terrain),
        ground_color=np.array(srgb255_to_linear(hex_to_rgb(config.zones.colors.default_ground)),
                              dtype=np.float32),
        zones=_zone_map(scene, config),
        roads=roads,
        road_grid=build_road_grid(roads, ROAD_CELL_M, ROAD_CELL_PADDING_M),
        roofs=roofs,
        wall_vertices=wall_vertices,
        walls=walls,
        building_points=points,
        building_keys=BuildingKeys.from_buildings(scene.buildings),
        water=water,
        water_map=_water_map(water) if water is not None and water.bodies else None,
        water_color=np.array(srgb255_to_linear(hex_to_rgb(config.zones.colors.water)),
                             dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# Ground zones
# ---------------------------------------------------------------------------


def _zone_map(scene: t.Any, config: SceneConfig) -> ZoneMap:
    """Zones and houses in the CPU ground-tile draw order, ready for the zone map.

    Order: dark zones, commercial zones, residential yards, house footprints
    (same as ground_tiles.generate_tile). Anything outside them is the plain
    ground color.

    Args:
        scene: Built Scene.
        config (SceneConfig): Working config.

    Returns:
        ZoneMap: Triangles in map clip space, the area covered, the texel size.
    """
    colors = config.zones.colors
    polygons: t.List[t.Any] = []
    layer_colors: t.List[t.Tuple[int, int, int]] = []
    # Dark zone colors come from the live config (not the color baked in at
    # scene build), so ground color edits show without rebuilding the scene.
    dark_colors = {
        "park": hex_to_rgb(colors.park_forest),
        "water": hex_to_rgb(colors.water),
        "industrial": hex_to_rgb(colors.industrial),
    }
    for zone in scene.dark_zones:
        polygons.append(zone.boundary)
        layer_colors.append(dark_colors.get(zone.zone_type, zone.base_color))
    commercial = hex_to_rgb(colors.commercial)
    for zone in scene.commercial_zones:
        polygons.append(zone.boundary)
        layer_colors.append(commercial)
    default_yard = hex_to_rgb(config.zones.house.yard_base_color)
    for zone in scene.residential_zones:
        polygons.append(zone.boundary)
        layer_colors.append(_get_zone_yard_color(zone, default_yard))
    for zone in scene.residential_zones:
        for house in zone.houses:
            polygons.append(house.footprint)
            layer_colors.append(house.base_color)

    return _build_map(polygons, np.array([srgb255_to_linear(c) for c in layer_colors]))


def _water_map(water: Water) -> ZoneMap:
    """The water as a top-down map: 1 on water, 0 elsewhere."""
    polygons = [body.polygon for body in water.bodies]
    return _build_map(polygons, np.ones((len(polygons), 3)))


def _build_map(polygons: t.List[t.Any], colors: np.ndarray) -> ZoneMap:
    """Polygons as a top-down color map around all of them.

    Args:
        polygons (list): Shapely polygons, later ones over earlier ones.
        colors (np.ndarray): (N, 3) linear color of each.

    Returns:
        ZoneMap: Triangles in map clip space, the area covered, the texel size.
    """
    if not polygons:
        return ZoneMap(np.zeros((0, ZONE_FLOATS), dtype=np.float32), (0.0, 0.0, 1.0, 1.0), (1, 1))
    x0, y0, x1, y1 = shapely.total_bounds(np.asarray(polygons, dtype=object))
    size = (
        int(min(MAX_TEXTURE_PX, max(1, np.ceil((x1 - x0) / ZONE_TEXEL_M)))),
        int(min(MAX_TEXTURE_PX, max(1, np.ceil((y1 - y0) / ZONE_TEXEL_M)))),
    )
    source, xy = _triangles(polygons)
    out = np.empty((len(xy), ZONE_FLOATS), dtype=np.float32)
    out[:, 0] = (xy[:, 0] - x0) / (x1 - x0) * 2.0 - 1.0
    out[:, 1] = (xy[:, 1] - y0) / (y1 - y0) * 2.0 - 1.0
    out[:, 2:5] = colors.astype(np.float32)[np.repeat(source, 3)]
    return ZoneMap(out, (float(x0), float(y0), float(x1), float(y1)), size)


def _triangles(polygons: t.List[t.Any]) -> t.Tuple[np.ndarray, np.ndarray]:
    """Constrained-Delaunay triangulate polygons, vectorized.

    Args:
        polygons (list): Shapely polygons.

    Returns:
        tuple[np.ndarray, np.ndarray]: (source polygon index per triangle,
        (3T, 2) triangle vertex xy in source order).
    """
    collections = shapely.constrained_delaunay_triangles(np.asarray(polygons, dtype=object))
    parts, source = shapely.get_parts(collections, return_index=True)
    ring = shapely.get_coordinates(shapely.get_exterior_ring(parts))
    # Each triangle ring is closed: 4 coordinates, the last repeating the first.
    xy = ring.reshape(len(parts), 4, 2)[:, :3, :].reshape(-1, 2)
    order = np.argsort(source, kind="stable")
    xy = xy.reshape(len(parts), 3, 2)[order].reshape(-1, 2)
    return source[order], xy


# ---------------------------------------------------------------------------
# Roads
# ---------------------------------------------------------------------------


def _get_road_color(segment: t.Any, config: SceneConfig) -> t.Tuple[float, float, float]:
    """A road's linear export color."""
    style = getattr(config.roads.export, _ROAD_STYLE_KEY[segment.road_type])
    return srgb255_to_linear(hex_to_rgb(style.color))


def _deck_triangles(
    segments: t.List[t.Any], config: SceneConfig, decks: BridgeDecks, terrain: Terrain
) -> np.ndarray:
    """Triangles of every raised road.

    Args:
        segments (list[RoadSegment]): Scene road segments.
        config (SceneConfig): Working config (export road colors).
        decks (BridgeDecks): The raised roads.
        terrain (Terrain): Ground under them.

    Returns:
        np.ndarray: (D, DECK_FLOATS) float32 vertices.
    """
    parts = [
        build_deck_triangles(profile, _get_road_color(segments[road], config), terrain)
        for road, profile in decks.profiles.items()
    ]
    return np.concatenate([np.zeros((0, DECK_FLOATS), dtype=np.float32), *parts])


def _road_segments(
    segments: t.List[t.Any], config: SceneConfig, decks: BridgeDecks
) -> np.ndarray:
    """One record per painted polyline edge of every road, in scene order (the draw order).

    Args:
        segments (list[RoadSegment]): Scene road segments.
        config (SceneConfig): Working config (export road colors).
        decks (BridgeDecks): Raised roads; only their parts on the ground are painted.

    Returns:
        np.ndarray: (S, ROAD_SEGMENT_FLOATS) float32.
    """
    records = []
    for road, segment in enumerate(segments):
        geom = segment.geometry
        if geom is None or len(geom) < 2:
            continue
        color = _get_road_color(segment, config)
        p0, p1 = geom[:-1, :2], geom[1:, :2]
        if road in decks.profiles:
            p0, p1 = get_painted_edges(decks.profiles[road])
        keep = np.linalg.norm(p1 - p0, axis=1) > 1e-6
        if not keep.any():
            continue
        edges = np.empty((int(keep.sum()), ROAD_SEGMENT_FLOATS), dtype=np.float32)
        edges[:, 0:2] = p0[keep]
        edges[:, 2:4] = p1[keep]
        edges[:, 4] = segment.width / 2.0
        edges[:, 5:8] = color
        records.append(edges)
    if not records:
        return np.zeros((0, ROAD_SEGMENT_FLOATS), dtype=np.float32)
    return np.concatenate(records)


def build_road_grid(roads: np.ndarray, cell_size: float, padding: float) -> RoadGrid:
    """List each road segment in every cell its padded bounding box touches.

    Args:
        roads: (S, ROAD_SEGMENT_FLOATS) segments.
        cell_size: Cell side in meters.
        padding: Distance past each segment's half width still listed, in meters.

    Returns:
        RoadGrid: Cells covering every segment; within a cell, segments keep
        their order in roads.
    """
    if len(roads) == 0:
        return RoadGrid((0.0, 0.0), cell_size, 1, 1, np.zeros(2, dtype=np.uint32),
                        np.zeros(0, dtype=np.uint32))
    reach = (roads[:, 4] + padding)[:, None].astype(np.float64)
    lo = np.minimum(roads[:, 0:2], roads[:, 2:4]) - reach
    hi = np.maximum(roads[:, 0:2], roads[:, 2:4]) + reach
    origin = lo.min(axis=0)
    first = np.floor((lo - origin) / cell_size).astype(np.int64)
    last = np.floor((hi - origin) / cell_size).astype(np.int64)
    cols, rows = (last.max(axis=0) + 1).tolist()

    spans = last - first + 1
    counts = spans[:, 0] * spans[:, 1]
    segment = np.repeat(np.arange(len(roads)), counts)
    offset = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    col = first[segment, 0] + offset % spans[segment, 0]
    row = first[segment, 1] + offset // spans[segment, 0]
    cell = row * cols + col
    order = np.lexsort((segment, cell))
    starts = np.searchsorted(cell[order], np.arange(rows * cols + 1))
    return RoadGrid(
        (float(origin[0]), float(origin[1])), cell_size, int(rows), int(cols),
        starts.astype(np.uint32), segment[order].astype(np.uint32),
    )


# ---------------------------------------------------------------------------
# Buildings
# ---------------------------------------------------------------------------

# Same fixed pseudo-moon the CPU building pass shades walls with.
_MOON_DIRECTION_2D = np.array([0.7071067811865476, 0.7071067811865476])


def _buildings(
    buildings: t.List[t.Any], config: SceneConfig, terrain: Terrain
) -> t.Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Wall triangles + per-wall records, roof triangles, and base points.

    Args:
        buildings (list[Building]): Scene buildings (CCW footprints), boxes
            and meshes in any order.
        config (SceneConfig): Working config (building colors, shade).
        terrain (Terrain): Ground the buildings stand on.

    Returns:
        tuple: (wall vertices, wall records, roof vertices, (B, 3) centroids at
        base height).
    """
    if not buildings or config.buildings is None:
        return (
            np.zeros(0, dtype=WALL_VERTEX_DTYPE),
            np.zeros((1, WALL_FLOATS), dtype=np.float32),
            np.zeros((0, ROOF_FLOATS), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float64),
        )
    boxes = [i for i, b in enumerate(buildings) if b.mesh is None]
    meshes = [i for i, b in enumerate(buildings) if b.mesh is not None]
    parts = []
    if boxes:
        parts.append(_boxes([buildings[i] for i in boxes], np.array(boxes), config, terrain))
    if meshes:
        parts.append(_meshes([buildings[i] for i in meshes], np.array(meshes), config, terrain))
    if len(parts) == 1:
        return parts[0]
    (vertices, walls, roofs, points), (more_vertices, more_walls, more_roofs, more_points) = parts
    more_vertices["wall"] += len(walls)
    all_points = np.empty((len(buildings), 3), dtype=np.float64)
    all_points[boxes], all_points[meshes] = points, more_points
    return (
        np.concatenate([vertices, more_vertices]), np.concatenate([walls, more_walls]),
        np.concatenate([roofs, more_roofs]), all_points,
    )


def _boxes(
    buildings: t.List[t.Any], indices: np.ndarray, config: SceneConfig, terrain: Terrain
) -> t.Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """As _buildings, for buildings drawn as their footprint pulled up to their height.

    Args:
        buildings (list[Building]): The buildings.
        indices (np.ndarray): (B,) each one's place in the scene's list.
        config (SceneConfig): Working config.
        terrain (Terrain): Ground the buildings stand on.
    """
    cfg = config.buildings
    wall_color = np.array(srgb255_to_linear(hex_to_rgb(cfg.wall_color)), dtype=np.float32)
    roof_color = np.array(srgb255_to_linear(hex_to_rgb(cfg.roof_color)), dtype=np.float32)

    counts = np.array([len(b.footprint) for b in buildings])
    p0 = np.concatenate([b.footprint for b in buildings]).astype(np.float64)
    p1 = np.concatenate([np.roll(b.footprint, -1, axis=0) for b in buildings]).astype(np.float64)
    bases = np.minimum.reduceat(terrain.get_heights(p0), np.cumsum(counts) - counts)
    building_index = np.repeat(np.arange(len(buildings), dtype=np.uint32), counts)
    edge_index = np.concatenate([np.arange(n) for n in counts])
    tops = (bases + np.array([b.height for b in buildings]))[building_index]
    base = bases[building_index]
    centroids = np.array([b.centroid for b in buildings], dtype=np.float64)
    wall_centroids = centroids[building_index]

    edge = p1 - p0
    length = np.linalg.norm(edge, axis=1)
    keep = length > 1e-9
    p0, p1, edge, length = p0[keep], p1[keep], edge[keep], length[keep]
    tops, base, wall_centroids = tops[keep], base[keep], wall_centroids[keep]
    building_index, edge_index = building_index[keep], edge_index[keep]

    normal = np.stack([edge[:, 1], -edge[:, 0]], axis=1) / length[:, None]
    alignment = np.maximum(0.0, normal @ _MOON_DIRECTION_2D)
    shade = (1.0 - cfg.face_shade_strength) + cfg.face_shade_strength * alignment

    walls = np.zeros((len(p0), WALL_FLOATS), dtype=np.float32)
    walls[:, 0:3] = wall_color[None, :] * shade[:, None]
    walls[:, 3] = length
    # Index into the window table built over the scene's building list.
    walls[:, 4] = indices.astype(np.uint32)[building_index].view(np.float32)
    walls[:, 5] = edge_index
    walls[:, 6] = np.arctan2(normal[:, 1], normal[:, 0])
    walls[:, 8:10] = wall_centroids
    walls[:, 10] = base

    n = len(p0)
    bottom = base - WALL_SINK_M
    corners = np.stack([
        np.c_[p0, bottom], np.c_[p1, bottom], np.c_[p1, tops],
        np.c_[p0, bottom], np.c_[p1, tops], np.c_[p0, tops],
    ], axis=1)
    us = np.stack([np.zeros(n), length, length, np.zeros(n), length, np.zeros(n)], axis=1)
    wall_vertices = np.zeros(n * 6, dtype=WALL_VERTEX_DTYPE)
    wall_vertices["pos"] = corners.reshape(-1, 3)
    wall_vertices["u"] = us.reshape(-1)
    wall_vertices["wall"] = np.repeat(np.arange(n, dtype=np.uint32), 6)

    roofs = _roofs(buildings, bases, roof_color)
    return wall_vertices, walls, roofs, np.c_[centroids, bases]


def _meshes(
    buildings: t.List[t.Any], indices: np.ndarray, config: SceneConfig, terrain: Terrain
) -> t.Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """As _boxes, for buildings with a mesh."""
    cfg = config.buildings
    wall_color = np.array(srgb255_to_linear(hex_to_rgb(cfg.wall_color)), dtype=np.float32)
    roof_color = np.array(srgb255_to_linear(hex_to_rgb(cfg.roof_color)), dtype=np.float32)
    triangles, owner, is_wall, normals = split_meshes([b.mesh for b in buildings])
    ground = terrain.get_heights(triangles[..., :2].reshape(-1, 2)).reshape(-1, 3).min(axis=1)
    bases = np.full(len(buildings), np.inf)
    np.minimum.at(bases, owner, ground)
    centroids = np.array([b.centroid for b in buildings], dtype=np.float64)
    placed = triangles.copy()
    placed[..., 2] += bases[owner][:, None]

    wall_owner = owner[is_wall]
    wall, distance, length, sample = find_walls(
        triangles[is_wall], wall_owner, normals[is_wall])
    building = wall_owner[sample]
    normal = normals[is_wall][sample]
    alignment = np.maximum(0.0, normal[:, :2] @ _MOON_DIRECTION_2D)
    shade = (1.0 - cfg.face_shade_strength) + cfg.face_shade_strength * alignment
    walls = np.zeros((max(len(length), 1), WALL_FLOATS), dtype=np.float32)
    if len(length):
        walls[:, 0:3] = wall_color[None, :] * shade[:, None]
        walls[:, 3] = length
        walls[:, 4] = indices.astype(np.uint32)[building].view(np.float32)
        walls[:, 5] = np.arange(len(building)) - np.searchsorted(building, building)
        walls[:, 6] = np.arctan2(normal[:, 1], normal[:, 0])
        walls[:, 8:10] = centroids[building]
        walls[:, 10] = bases[building]
    corners = placed[is_wall].reshape(-1, 3)
    on_ground = triangles[is_wall][..., 2].reshape(-1) < _ON_GROUND_M
    corners[on_ground, 2] -= WALL_SINK_M
    wall_vertices = np.zeros(len(corners), dtype=WALL_VERTEX_DTYPE)
    wall_vertices["pos"] = corners
    wall_vertices["u"] = distance.reshape(-1)
    wall_vertices["wall"] = np.repeat(wall, 3)

    top = placed[~is_wall].reshape(-1, 3)
    roofs = np.empty((len(top), ROOF_FLOATS), dtype=np.float32)
    roofs[:, 0:3] = top
    roofs[:, 3:6] = roof_color
    roofs[:, 6:8] = centroids[np.repeat(owner[~is_wall], 3)]
    return wall_vertices, walls, roofs, np.c_[centroids, bases]


def _roofs(buildings: t.List[t.Any], bases: np.ndarray, roof_color: np.ndarray) -> np.ndarray:
    """Triangulated roofs at each building's base plus its height.

    Args:
        buildings (list[Building]): Scene buildings.
        bases (np.ndarray): (B,) base height of each building.
        roof_color (np.ndarray): Linear roof color.

    Returns:
        np.ndarray: (N, ROOF_FLOATS) float32 vertices.
    """
    counts = [len(b.footprint) for b in buildings]
    rings = shapely.linearrings(
        np.concatenate([b.footprint for b in buildings]),
        indices=np.repeat(np.arange(len(buildings)), counts),
    )
    source, xy = _triangles(list(shapely.polygons(rings)))
    vertex_building = np.repeat(source, 3)
    tops = bases + np.array([b.height for b in buildings])
    centroids = np.array([b.centroid for b in buildings], dtype=np.float32)
    out = np.empty((len(xy), ROOF_FLOATS), dtype=np.float32)
    out[:, 0:2] = xy
    out[:, 2] = tops[vertex_building]
    out[:, 3:6] = roof_color
    out[:, 6:8] = centroids[vertex_building]
    return out
