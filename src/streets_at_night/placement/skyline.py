"""Swap a scene's boxes for real 3D buildings around a point.

Buildings come from the best source there is for each one:

1. A published 3D model (``data.scene_layers``).
2. The parts it is mapped in on OSM (``building_parts``), when no model covers it.
   Mostly landmarks.
3. Its OSM footprint, shaped by lidar (``roof_tiers``).
4. The box the scene already has. Also what everything but the tall buildings
   gets: real shapes are for the skyline, and a city of them is slow to draw.

Only the drawn buildings change. Lights, zones and parking were placed around
the scene's own buildings and stay where they are.
"""

import copy
import dataclasses
import typing as t
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely

from ..camera.coordinates import CoordinateTransformer
from ..data.lidar_loader import get_tiles, iter_tiles, load_lidar_tile
from ..data.scene_layers import LeafMeshes, SceneLayerReader, get_places
from ..models.building import Building
from .building_parts import build_part_meshes
from .roof_tiers import build_tiers

# A box is replaced when models cover this share of it. Houses go at the first
# touch: many of them were made up to fill a street the model really knows.
_COVERED_SHARE: float = 0.3
_COVERED_HOUSE_SHARE: float = 0.02
# A box this much taller than what was surveyed there was built later: keep it.
_REBUILT_RATIO: float = 1.5
_REBUILT_EXTRA_M: float = 20.0
# Parts of models lower than this are pavement and walls.
_MIN_MODEL_M: float = 2.0
# Parts shape a box only if they fill this share of it; often just a wing is mapped.
_FILLED_SHARE: float = 0.7
# Lidar is only worth a download for buildings this big.
_MIN_LIDAR_M2: float = 300.0
_LIDAR_TILES_AT_ONCE: int = 4
# Triangles whose normal is this close to level are walls (gpu.mesh_buffers agrees).
WALL_NORMAL_Z: float = 0.02
# Models stack parts on the same outline; taller ones stand this share of their
# height further in, so their walls never share a plane.
_INSET_SHARE: float = 0.002

# Told (pieces done, pieces in all) as a load goes on.
ProgressCallback = t.Callable[[int, int], None]


def _ignore_progress(done: int, total: int) -> None:
    """For callers that don't show progress."""


class Skyline:
    """The real buildings loaded so far, merged into a scene's own list."""

    def __init__(
        self, buildings: list[Building], transformer: CoordinateTransformer, cache_dir: Path
    ) -> None:
        """Start with the scene's buildings, none replaced.

        Args:
            buildings: The scene's buildings (never changed).
            transformer: ENU <-> WGS84 converter of the scene.
            cache_dir: Region cache directory.
        """
        self._base = buildings
        self._transformer = transformer
        self._cache_dir = cache_dir
        rings = [shapely.linearrings(b.footprint) for b in buildings]
        self._outlines = shapely.make_valid(shapely.polygons(rings)) if rings else np.zeros(0, object)
        self._areas = shapely.area(self._outlines)
        self._tree = shapely.STRtree(self._outlines)
        self._heights = np.array([b.height for b in buildings], dtype=np.float64)
        self._is_house = np.array([b.building_kind == "house" for b in buildings], dtype=bool)
        self._readers: dict[str, SceneLayerReader] = {}
        self._leaves: set[str] = set()
        self._models: list[Building] = []
        self._tallest = np.zeros(len(buildings))       # highest model over each box
        # Where models lie over boxes: (model, box), and (m2 shared, share of the model).
        self._pairs = np.zeros((0, 2), dtype=np.int64)
        self._overlaps = np.zeros((0, 2))
        self._mapped: dict[int, Building] = {}           # box -> its shape from OSM parts
        self._has_parts = False
        self._measured: dict[int, Building | None] = {}  # box -> lidar shape; None = keep the box

    def load_models(
        self, center: t.Sequence[float], radius_m: float,
        on_progress: ProgressCallback = _ignore_progress,
    ) -> bool:
        """Load the 3D models around a point.

        Args:
            center: (x, y) ENU meters.
            radius_m: How far from it to load.
            on_progress: Told how many pieces of the city model are loaded.

        Returns:
            True when there were new ones.

        Raises:
            OSError: A download failed. What was loaded before it is kept.
        """
        lat, lon, _ = self._transformer.enu_to_wgs84(float(center[0]), float(center[1]))
        for layers in get_places(lat, lon):
            found = []
            for layer in layers:
                reader = self._readers.setdefault(
                    layer.url, SceneLayerReader(layer, self._cache_dir))
                found += [(reader, leaf) for leaf in reader.find_leaves(lat, lon, radius_m)]
            if not found:
                continue  # inside the place's box, but nothing was modeled here
            new = [(reader, leaf) for reader, leaf in found if leaf.url not in self._leaves]
            for count, (reader, leaf) in enumerate(new):
                on_progress(count, len(new))
                self._add_models(reader.read(leaf), leaf.url)
                self._leaves.add(leaf.url)
            return bool(new)
        return False

    def add_parts(self, parts: gpd.GeoDataFrame) -> bool:
        """Shape the buildings that are mapped in parts. Only the first call does.

        Args:
            parts: From osm_loader.load_building_parts.

        Returns:
            True when that shaped any building.
        """
        if self._has_parts:
            return False
        self._has_parts = True
        outlines, meshes = build_part_meshes(parts, self._transformer)
        if not outlines or not self._base:
            return False
        shapes = np.array(outlines, dtype=object)
        part, box = self._tree.query(shapes, predicate="intersects")
        shared = shapely.area(shapely.intersection(shapes[part], self._outlines[box]))
        is_on = shared >= 0.5 * shapely.area(shapes[part])
        for i in np.unique(box[is_on]).tolist():
            members = part[is_on & (box == i)]
            filled = shapely.area(shapely.intersection(
                shapely.union_all(shapes[members]), self._outlines[i]))
            mesh = np.concatenate([meshes[m] for m in members])
            top = float(mesh[..., 2].max())
            if filled < _FILLED_SHARE * self._areas[i] or _is_rebuilt(self._heights[i], top):
                continue
            self._mapped[i] = dataclasses.replace(self._base[i], height=top, mesh=mesh)
        return bool(self._mapped)

    def load_lidar(
        self, center: t.Sequence[float], radius_m: float,
        on_progress: ProgressCallback = _ignore_progress,
    ) -> t.Iterator[bool]:
        """Shape the bigger buildings no model covers around a point, nearest first.

        Nothing happens until the result is iterated, and stopping early is fine.

        Args:
            center: (x, y) ENU meters.
            radius_m: How far from it to go.
            on_progress: Told how many lidar tiles are done.

        Yields:
            After every few tiles: True when they changed any building.

        Raises:
            OSError: A download failed. What was shaped before it is kept.
        """
        replaced, _ = self._match(0.0)
        near = self._tree.query(shapely.Point(center).buffer(radius_m))
        wanted = np.array([
            i for i in near
            if not replaced[i] and not self._is_house[i] and i not in self._measured
            and i not in self._mapped and self._areas[i] >= _MIN_LIDAR_M2
        ], dtype=np.int64)
        if len(wanted) == 0:
            return
        middles = np.array([self._base[i].centroid for i in wanted])
        lats, lons = self._transformer.enu_to_wgs84_batch(middles[:, 0], middles[:, 1])
        away = np.hypot(*(middles - np.asarray(center[:2])).T)
        tiles = sorted(
            iter_tiles(get_tiles(lats, lons)), key=lambda entry: away[entry[1]].min())
        with ThreadPoolExecutor(_LIDAR_TILES_AT_ONCE) as pool:
            for start in range(0, len(tiles), _LIDAR_TILES_AT_ONCE):
                on_progress(start, len(tiles))
                batch = tiles[start:start + _LIDAR_TILES_AT_ONCE]
                rasters = pool.map(lambda entry: load_lidar_tile(entry[0], self._cache_dir), batch)
                changed = False
                for (_, members), heights in zip(batch, rasters):
                    for i in wanted[members]:
                        shaped = None if heights is None else self._measure(self._base[i], heights)
                        self._measured[int(i)] = shaped
                        changed |= shaped is not None
                yield changed

    def take_snapshot(self) -> "Skyline":
        """What is loaded now, to read on another thread while this one loads more."""
        snapshot = copy.copy(self)
        snapshot._models = list(self._models)
        snapshot._mapped = dict(self._mapped)
        snapshot._measured = dict(self._measured)
        snapshot._tallest = self._tallest.copy()
        return snapshot

    def get_buildings(self, lidar: bool = True, min_height_m: float = 0.0) -> list[Building]:
        """Every building to draw: the scene's own, with the real ones swapped in.

        Args:
            lidar: False leaves the ones shaped by lidar as boxes.
            min_height_m: Buildings really lower than this stay boxes. Goes by the
                surveyed height: OSM lists many towers as a few meters high.
        """
        replaced, dropped = self._match(min_height_m)
        shaped = {
            i: building for i, building in self._measured.items()
            if lidar and building is not None and building.height >= min_height_m
        }
        shaped.update({
            i: building for i, building in self._mapped.items() if building.height >= min_height_m
        })
        boxes = [
            shaped.get(i, building)
            for i, building in enumerate(self._base) if not replaced[i]
        ]
        classes = self._get_model_classes()
        models = [
            dataclasses.replace(
                model, building_kind=self._base[box].building_kind,
                zone_class=self._base[box].zone_class,
            ) if (box := classes.get(i)) is not None else model
            for i, model in enumerate(self._models) if not dropped[i]
        ]
        return boxes + models

    # ------------------------------------------------------------------
    # Matching models with boxes
    # ------------------------------------------------------------------

    def _match(self, min_height_m: float) -> tuple[np.ndarray, np.ndarray]:
        """Which boxes the models replace, and which models aren't drawn.

        A model isn't drawn when a newer box replaces it, or when it is lower than
        ``min_height_m`` and not the podium or wing of a building that is taller.
        """
        model, box = self._pairs.T
        mostly_on = self._overlaps[:, 1] >= 0.5
        is_kept = np.array([m.height >= min_height_m for m in self._models], dtype=bool)
        is_tall = self._get_covered(is_kept)
        is_kept[model[mostly_on & is_tall[box]]] = True
        covered = self._get_covered(is_kept)
        rebuilt = covered & _is_rebuilt(self._heights, self._tallest)
        is_kept[model[mostly_on & rebuilt[box]]] = False
        return covered & ~rebuilt, ~is_kept

    def _get_covered(self, is_kept: np.ndarray) -> np.ndarray:
        """Which boxes the kept models cover enough of to replace."""
        model, box = self._pairs.T
        area = np.bincount(
            box, self._overlaps[:, 0] * is_kept[model], minlength=len(self._base))
        needed = np.where(self._is_house, _COVERED_HOUSE_SHARE, _COVERED_SHARE)
        return area > needed * np.maximum(self._areas, 1e-6)

    def _get_model_classes(self) -> dict[int, int]:
        """The box each model overlaps the most."""
        best: dict[int, tuple[float, int]] = {}
        for (model, box), share in zip(self._pairs.tolist(), self._overlaps[:, 1].tolist()):
            best[model] = max(best.get(model, (0.0, -1)), (share, box))
        return {model: box for model, (_, box) in best.items()}

    def _add_models(self, meshes: LeafMeshes, url: str) -> None:
        """Turn a leaf's meshes into buildings and find the boxes they cover."""
        points = meshes.triangles.reshape(-1, 3)
        enu = self._transformer.wgs84_to_enu_batch(points[:, 1], points[:, 0])
        enu[:, 2] = points[:, 2]
        first = len(self._models)
        models, roofs, owner = build_models(
            enu.reshape(-1, 3, 3), meshes.feature, meshes.ids, zlib.crc32(url.encode()))
        self._models += models
        if len(roofs) == 0 or len(self._base) == 0:
            return
        triangles = shapely.polygons(shapely.linearrings(roofs))
        roof, box = self._tree.query(triangles, predicate="intersects")
        shared = shapely.area(shapely.intersection(triangles[roof], self._outlines[box]))
        tops = np.array([model.height for model in models])
        np.maximum.at(self._tallest, box, tops[owner[roof]])
        areas = np.bincount(owner, shapely.area(triangles), minlength=len(models))
        pairs, where = np.unique(np.stack([owner[roof], box], axis=1), axis=0, return_inverse=True)
        totals = np.bincount(where.reshape(-1), shared, minlength=len(pairs))
        shares = totals / np.maximum(areas[pairs[:, 0]], 1e-6)
        self._pairs = np.concatenate([self._pairs, pairs + [first, 0]])
        self._overlaps = np.concatenate([self._overlaps, np.stack([totals, shares], axis=1)])

    def _measure(self, building: Building, heights: t.Any) -> Building | None:
        """A building shaped by lidar; None to keep its box."""

        def get_heights(points: np.ndarray) -> np.ndarray:
            return heights.sample(*self._transformer.enu_to_wgs84_batch(points[:, 0], points[:, 1]))

        mesh = build_tiers(building.footprint, get_heights)
        if mesh is None:
            return None
        top = float(mesh[..., 2].max())
        if _is_rebuilt(building.height, top):
            return None
        return dataclasses.replace(building, height=top, mesh=mesh)


def _is_rebuilt(height: t.Any, surveyed: t.Any) -> t.Any:
    """True where a building is far taller than the survey found: it is newer."""
    return height > _REBUILT_RATIO * surveyed + _REBUILT_EXTRA_M


def build_models(
    triangles: np.ndarray, feature: np.ndarray, ids: np.ndarray, salt: int
) -> tuple[list[Building], np.ndarray, np.ndarray]:
    """Buildings from meshes grouped by feature.

    Args:
        triangles: (T, 3, 3) ENU x, y and meters above sea level.
        feature: (T,) feature of each triangle, in ascending order.
        ids: (F,) id of each feature.
        salt: Mixed into the window seeds, so two leaves' ids don't light alike.

    Returns:
        The buildings, the (R, 3, 2) outlines of their roof triangles, and the
        (R,) building each roof triangle belongs to.
    """
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    size = np.linalg.norm(normals, axis=1)
    level = normals[:, 2] / np.maximum(size, 1e-12)
    # Undersides are never seen from the air.
    keep = (size > 1e-4) & (level > -WALL_NORMAL_Z)
    triangles, feature, level = triangles[keep], feature[keep], level[keep]
    buildings: list[Building] = []
    roofs = [np.zeros((0, 3, 2))]
    owners = [np.zeros(0, dtype=np.int64)]
    starts = np.nonzero(np.diff(feature, prepend=-1))[0]
    for start, end in zip(starts, [*starts[1:], len(feature)]):
        mesh = triangles[start:end].copy()
        mesh[..., 2] -= mesh[..., 2].min()
        height = float(mesh[..., 2].max())
        is_roof = level[start:end] >= WALL_NORMAL_Z
        hull = shapely.convex_hull(shapely.multipoints(mesh[..., :2].reshape(-1, 2)))
        if height < _MIN_MODEL_M or not is_roof.any() or hull.geom_type != "Polygon":
            continue
        middle = np.asarray(hull.centroid.coords[0])
        reach = max(float(np.abs(mesh[..., :2] - middle).max()), 1.0)
        mesh[..., :2] = middle + (mesh[..., :2] - middle) * (
            1.0 - min(_INSET_SHARE * height / reach, 0.1))
        roofs.append(mesh[is_roof][..., :2])
        owners.append(np.full(int(is_roof.sum()), len(buildings)))
        is_home = height < 10.0 and hull.area < 300.0
        buildings.append(Building(
            footprint=np.asarray(shapely.geometry.polygon.orient(hull).exterior.coords)[:-1],
            height=height,
            building_kind="yes",
            window_seed=(int(ids[feature[start]]) * 2654435761 + salt) % 2**32,
            zone_class="residential" if is_home else "commercial",
            mesh=mesh,
        ))
    return buildings, np.concatenate(roofs), np.concatenate(owners)
