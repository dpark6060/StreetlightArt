"""Light that building walls and roofs catch from the pools around them.

``building_pass`` records which wall or roof each pixel shows
(``BuildingSurfaces``); ``render_building_light`` finds where on that surface the
pixel is and adds up the pools of the lights around it. Only streetlights,
parking lights and headlights count: signs, storefronts and taillights light the
ground alone.

An approximation, not bounced light, and the same one as ``building_match`` in
gpu/shaders/city_decals.wgsl:

- A wall catches a light in front of it, brightest level with the ground at the
  light and fading upward. A pole light more than its own height away meets the
  wall more squarely than the ground, so the wall catches more of it.
- A roof under a light catches the beam on its way to the ground: each point gets
  what the ground gets where the ray through that point lands.
"""

import typing as t
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image, ImageDraw

from ..camera.camera import Camera
from ..models.illumination import BeamIllumination, DirectionalConeIllumination
from .backend import RenderBackend
from .color_space import srgb255_to_linear
from .illumination_pass import (
    _apply_soft_knee,
    _directional_cone_falloff,
    _is_light_visible,
    _physical_falloff,
    _smoothstep,
    compute_pool_peak,
    effective_pool_radius,
    get_beam_distance,
    get_pool_center,
    get_pool_reach,
)
from .raycast import GroundHit

if t.TYPE_CHECKING:
    from ..config.schema import SceneConfig
    from ..models.light_source import LightSource
    from ..scene.scene import Scene

# Shared with city_decals.wgsl: light at a wall's foot fades out this far up it,
# and this much further per meter between the wall and the light.
WALL_RISE_M: float = 6.0
WALL_SLOPE: float = 0.15
# Also shared: how strongly walls catch pole lights, on top of the physical ratio
# in _get_surface_share. A look setting.
POLE_WALL_GAIN: float = 2.0

# Pixel-light pairs evaluated at once (bounds memory).
_PAIRS_PER_CHUNK: int = 2_000_000
# Cell of the grid that pairs pixels with lights; pools reach 10 to 60 m.
_CELL_M: float = 15.0


@dataclass
class SurfacePoints:
    """Points on building surfaces.

    Attributes:
        xyz: (N, 3) positions in ENU meters.
        normal: (N, 2) outward direction of each wall; zero on roofs.
        is_roof: (N,) True on roofs.
    """

    xyz: np.ndarray
    normal: np.ndarray
    is_roof: np.ndarray


class BuildingSurfaces:
    """Which building face each pixel shows.

    Faces are drawn in the same order and with the same polygons as the picture,
    so a face hidden there is hidden here.
    """

    def __init__(self, width: int, height: int) -> None:
        """Start with no building anywhere.

        Args:
            width (int): Frame width in pixels.
            height (int): Frame height in pixels.
        """
        self._ids = Image.new("I", (width, height), 0)
        self._draw = ImageDraw.Draw(self._ids)
        # Per face: outward normal (2; zero for a roof), then the lowest and
        # highest corner (3 + 3). Face n has id n + 1.
        self._faces: t.List[t.Tuple[float, ...]] = []

    def add_face(
        self,
        screen_vertices: t.List[t.Tuple[float, float]],
        corners: np.ndarray,
        normal: t.Sequence[float] = (0.0, 0.0),
    ) -> None:
        """Draw one face over whatever is there.

        Args:
            screen_vertices: The polygon drawn for it, in pixels.
            corners: (K, 3) world-space corners.
            normal: Outward direction of a wall; leave out for a roof.
        """
        self._faces.append((*normal, *corners.min(axis=0), *corners.max(axis=0)))
        self._draw.polygon(screen_vertices, fill=len(self._faces))

    def get_mask(self) -> np.ndarray:
        """(H, W) True where a pixel shows a building."""
        return np.asarray(self._ids) > 0

    def get_points(self, gbuffer: GroundHit, camera: Camera) -> SurfacePoints:
        """Where on its face each building pixel is, in ``get_mask`` order.

        Args:
            gbuffer (GroundHit): The frame's rays.
            camera (Camera): Render camera.

        Returns:
            SurfacePoints: One point per building pixel. A pixel at a polygon's
            rim can look just past the face, so points are kept within its box.
        """
        ids = np.asarray(self._ids)
        mask = ids > 0
        faces = np.array(self._faces, dtype=np.float32).reshape(-1, 8)[ids[mask] - 1]
        normal, low, high = faces[:, 0:2], faces[:, 2:5], faces[:, 5:8]
        is_roof = ~normal.any(axis=1)
        rays = gbuffer.ray_dirs[mask]
        eye = camera.position.astype(np.float32)
        to_roof = high[:, 2] - eye[2]
        to_wall = _get_wall_corner(normal, low, high) - eye[:2]
        gap = np.where(is_roof, to_roof, (normal * to_wall).sum(axis=1))
        closing = np.where(is_roof, rays[:, 2], (normal * rays[:, :2]).sum(axis=1))
        distance = gap / np.where(np.abs(closing) < 1e-6, 1e-6, closing)
        xyz = eye + rays * distance[:, None]
        return SurfacePoints(np.clip(xyz, low, high), normal, is_roof)


def _get_wall_corner(normal: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """One end of each wall, from its bounding box.

    A wall runs from low x, low y to high x, high y when its normal's components
    differ in sign, and across the other diagonal when they agree.
    """
    rises = normal[:, 0] * normal[:, 1] <= 0.0
    return np.stack([low[:, 0], np.where(rises, low[:, 1], high[:, 1])], axis=1)


def lights_buildings(config: "SceneConfig") -> bool:
    """Whether buildings catch any light with this config."""
    return config.buildings is not None and config.buildings.reflectance > 0.0


def render_building_light(
    scene: "Scene",
    camera: Camera,
    backend: RenderBackend,
    gbuffer: GroundHit,
    surfaces: BuildingSurfaces,
) -> None:
    """Add the light every visible wall and roof catches to the linear buffer.

    Args:
        scene (Scene): Scene with the lights and config.
        camera (Camera): Render camera.
        backend (RenderBackend): Target (must support add_linear).
        gbuffer (GroundHit): The frame's rays.
        surfaces (BuildingSurfaces): Faces drawn by the building pass.
    """
    mask = surfaces.get_mask()
    if not mask.any():
        return
    light = get_caught_light(surfaces.get_points(gbuffer, camera), scene, camera)
    light *= scene.config.buildings.reflectance
    knee = scene.config.lights.illumination
    layer = np.zeros((*mask.shape, 3), dtype=np.float32)
    layer[mask] = _apply_soft_knee(light, knee.knee_start, knee.knee_max)
    backend.add_linear(layer)


def get_caught_light(points: SurfacePoints, scene: "Scene", camera: Camera) -> np.ndarray:
    """Pool light reaching each point, before reflectance and the soft knee.

    Args:
        points (SurfacePoints): Points on walls and roofs.
        scene (Scene): Scene with the lights and config.
        camera (Camera): Render camera (lights dim with distance from it).

    Returns:
        np.ndarray: (N, 3) float32 linear RGB.
    """
    grid = _PointGrid(points)
    total = np.zeros((len(points.xyz), 3), dtype=np.float32)
    # Lights of one fixture share their falloff curve, so each group runs as arrays.
    groups = defaultdict(list)
    for light in scene.lights:
        model = light.illumination
        if isinstance(model, BeamIllumination):
            direction = None if model.direction is None else (1.0, 0.0)
            groups[replace(model, direction=direction, offset=(0.0, 0.0))].append(light)
        elif isinstance(model, DirectionalConeIllumination):
            groups[replace(model, direction=(1.0, 0.0))].append(light)
    for model, lights in groups.items():
        _add_group(total, grid, model, lights, scene, camera)
    unsorted = np.empty_like(total)
    unsorted[grid.order] = total
    return unsorted


def _add_group(
    total: np.ndarray,
    grid: "_PointGrid",
    model: t.Union[BeamIllumination, DirectionalConeIllumination],
    lights: t.List["LightSource"],
    scene: "Scene",
    camera: Camera,
) -> None:
    """Add the light of every light sharing one pool model to total, in place.

    Args:
        total (np.ndarray): (N, 3) running sum, in the grid's order.
        grid (_PointGrid): Points on walls and roofs.
        model: The lights' pool model, turned to face east if it has a direction.
        lights (list[LightSource]): Lights with that model.
        scene (Scene): Scene config.
        camera (Camera): Render camera.
    """
    reach = np.array([get_pool_reach(light) for light in lights], dtype=np.float32)
    radius = np.array([effective_pool_radius(light) for light in lights], dtype=np.float32)
    positions = np.array(
        [(*get_pool_center(light), light.position[2]) for light in lights], dtype=np.float32)
    points = grid.points
    cells, near = grid.get_cells_near(positions[:, :2], reach)
    radiance = _get_radiance(lights, np.unique(near), scene, camera)
    bright = radiance[near].any(axis=1)
    # Heading of each light, to turn its pool east; no matter for round pools.
    heading = np.array(
        [light.illumination.direction or (1.0, 0.0) for light in lights], dtype=np.float32)
    for pixel, light in grid.get_pairs(cells[bright], near[bright]):
        offset = points.xyz[pixel, :2] - positions[light, :2]
        share, spread = _get_surface_share(
            points, pixel, offset, positions[light, 2], isinstance(model, BeamIllumination))
        offset *= spread[:, None]
        ahead, aside = heading[light, 0], heading[light, 1]
        along = offset[:, 0] * ahead + offset[:, 1] * aside
        across = offset[:, 1] * ahead - offset[:, 0] * aside
        if isinstance(model, BeamIllumination) and model.direction is not None:
            distance = get_beam_distance(along, across, model.stretch)
        else:
            distance = np.hypot(offset[:, 0], offset[:, 1])
        keep = (share > 0.0) & (distance < radius[light])
        if not keep.any():
            continue
        pixel, light, distance = pixel[keep], light[keep], distance[keep]
        if isinstance(model, BeamIllumination):
            # The curve depends only on angles, so it runs on a pole 1 m high.
            falloff = _physical_falloff(
                distance / positions[light, 2], 1.0, np.tan(np.radians(model.beam_angle_deg / 2.0)),
                model.bulb_fraction, model.reflector_falloff,
            )
        else:
            falloff = _directional_cone_falloff(along[keep], across[keep], model)
        first = pixel.min()
        amount = (share[keep] * falloff)[:, None] * radiance[light]
        for channel in range(3):
            summed = np.bincount(pixel - first, weights=amount[:, channel])
            total[first:first + len(summed), channel] += summed.astype(np.float32)


def _get_surface_share(
    points: SurfacePoints,
    pixel: np.ndarray,
    offset: np.ndarray,
    light_height: np.ndarray,
    on_poles: bool,
) -> t.Tuple[np.ndarray, np.ndarray]:
    """How much of a pool each point catches, and where in the pool to read it.

    Args:
        points (SurfacePoints): Points on walls and roofs.
        pixel (np.ndarray): (P,) point index of each pair.
        offset (np.ndarray): (P, 2) from the light to the point.
        light_height (np.ndarray): (P,) height of each pair's light.
        on_poles (bool): The lights are pole lights, not headlights.

    Returns:
        tuple[np.ndarray, np.ndarray]: (P,) share of what the ground gets there (a
        wall can catch more than the ground), and (P,) factor that stretches the
        offset to where the ray through a roof meets the ground.
    """
    z = points.xyz[pixel, 2]
    is_roof = points.is_roof[pixel]
    distance = np.hypot(offset[:, 0], offset[:, 1])
    in_front = -(points.normal[pixel] * offset).sum(axis=1) / np.maximum(distance, 1.0)
    wash = _smoothstep(in_front, 0.0, 1.0) * (
        1.0 - _smoothstep(z - WALL_SLOPE * distance, 0.0, WALL_RISE_M))
    if on_poles:
        # Wall light / ground light = distance / pole height (times facing, above).
        wash = wash * POLE_WALL_GAIN * np.maximum(1.0, distance / light_height)
    clearance = light_height - z
    under_light = is_roof & (clearance > 0.0)
    spread = np.where(under_light, light_height / np.where(under_light, clearance, 1.0), 1.0)
    return np.where(is_roof, under_light, wash), spread


def _get_radiance(
    lights: t.List["LightSource"], used: np.ndarray, scene: "Scene", camera: Camera
) -> np.ndarray:
    """Linear RGB at the peak of each light's pool, zero for lights not in used.

    Args:
        lights (list[LightSource]): The lights.
        used (np.ndarray): Indices of the lights near any point.
        scene (Scene): Scene config.
        camera (Camera): Render camera.

    Returns:
        np.ndarray: (L, 3) float32. Lights the ground pass would skip as too dim
        are zero too.
    """
    atmosphere = scene.config.atmosphere
    everywhere = (-np.inf, -np.inf, np.inf, np.inf)
    out = np.zeros((len(lights), 3), dtype=np.float32)
    for index in used:
        light = lights[index]
        if _is_light_visible(light, everywhere, camera.position, atmosphere.falloff_distance,
                             atmosphere.min_brightness_threshold):
            peak = compute_pool_peak(light, atmosphere.illumination_brightness, camera.position,
                                     atmosphere.falloff_distance)
            out[index] = peak * np.array(srgb255_to_linear(light.color))
    return out


class _PointGrid:
    """Points sorted into square cells, to find those near each light.

    Attributes:
        order: (N,) sorts the original points by cell.
        points: The points in that order.
    """

    def __init__(self, points: SurfacePoints) -> None:
        """Sort points into cells.

        Args:
            points (SurfacePoints): At least one point.
        """
        xy = points.xyz[:, :2]
        self._origin = xy.min(axis=0)
        cell = np.floor((xy - self._origin) / _CELL_M).astype(np.int64)
        self._limit = cell.max(axis=0)
        key = self._get_key(cell[:, 0], cell[:, 1])
        self.order = np.argsort(key, kind="stable")
        self.points = SurfacePoints(
            points.xyz[self.order], points.normal[self.order], points.is_roof[self.order])
        self._cells, self._starts, self._sizes = np.unique(
            key[self.order], return_index=True, return_counts=True)

    def _get_key(self, col: np.ndarray, row: np.ndarray) -> np.ndarray:
        """One number per cell."""
        return col * (self._limit[1] + 1) + row

    def get_cells_near(
        self, light_xy: np.ndarray, reach: np.ndarray
    ) -> t.Tuple[np.ndarray, np.ndarray]:
        """Occupied cells that lights reach.

        Args:
            light_xy (np.ndarray): (L, 2) lights.
            reach (np.ndarray): (L,) distance each light reaches.

        Returns:
            tuple[np.ndarray, np.ndarray]: Cell and light index of each match,
            cell by cell.
        """
        low, high = light_xy - reach[:, None], light_xy + reach[:, None]
        first = np.maximum(np.floor((low - self._origin) / _CELL_M).astype(np.int64), 0)
        last = np.minimum(np.floor((high - self._origin) / _CELL_M).astype(np.int64), self._limit)
        spans = np.maximum(last - first + 1, 0)
        counts = spans[:, 0] * spans[:, 1]
        light = np.repeat(np.arange(len(light_xy)), counts)
        step = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        rows = spans[light, 1]
        key = self._get_key(first[light, 0] + step // rows, first[light, 1] + step % rows)
        cell = np.minimum(np.searchsorted(self._cells, key), len(self._cells) - 1)
        occupied = self._cells[cell] == key
        cell, light = cell[occupied], light[occupied]
        by_cell = np.argsort(cell, kind="stable")
        return cell[by_cell], light[by_cell]

    def get_pairs(
        self, cell: np.ndarray, light: np.ndarray
    ) -> t.Iterator[t.Tuple[np.ndarray, np.ndarray]]:
        """Point and light index of every pair, a bounded number at a time.

        Args:
            cell (np.ndarray): Cell of each match, from get_cells_near.
            light (np.ndarray): Light of each match.
        """
        ends = np.cumsum(self._sizes[cell])
        # Index of each match's first point, minus the pairs before it.
        shift = self._starts[cell] - (ends - self._sizes[cell])
        count = int(ends[-1]) if len(ends) else 0
        for low in range(0, count, _PAIRS_PER_CHUNK):
            pair = np.arange(low, min(low + _PAIRS_PER_CHUNK, count))
            match = np.searchsorted(ends, pair, side="right")
            yield pair + shift[match], light[match]
