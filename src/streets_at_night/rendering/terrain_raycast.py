"""First terrain hit of camera rays, as a heightfield horizon scan.

Rays are grouped by compass direction. Along one direction the ground is sampled
outward from the camera and each sample gets a slope, its rise over its
horizontal distance. A ray first hits where the steepest slope so far reaches
the ray's own slope, and that running maximum only grows, so every ray is one
binary search instead of a march of its own.
"""

import math

import numpy as np

from ..camera.camera import Camera
from ..models.terrain import Terrain

# At least this many ground samples from the camera to the end of the scan, for
# terrains whose grid is coarser than that (flat ground is one cell).
_MIN_SAMPLES: int = 2048

# Slopes are clamped to this either way, so that each direction's slopes fit in
# their own band of one sorted array.
_SLOPE_LIMIT: float = 1e4

# Ground directions sampled at once, to bound temporary memory.
_DIRECTIONS_PER_BLOCK: int = 128

# Smallest horizontal part of a unit ray; keeps straight-down rays finite.
_MIN_HORIZONTAL: float = 1e-9


def get_terrain_distances(
    terrain: Terrain, camera: Camera, directions: np.ndarray, azimuth_step: float
) -> np.ndarray:
    """Distance along each ray to the terrain the camera sees there.

    Ground nearer than the camera's near plane, past its far plane, or off the
    terrain grid is ignored, as it isn't drawn.

    Args:
        terrain: The ground.
        camera: Camera the rays start from.
        directions: (N, 3) unit ray directions, all in front of the camera.
        azimuth_step: Rays are traced along the nearest of a set of compass
            directions this far apart, in radians.

    Returns:
        (N,) distances in meters, inf where a ray meets no ground.
    """
    directions = np.asarray(directions, dtype=np.float64)
    azimuths, rows = _get_ray_azimuths(camera.get_forward(), directions, azimuth_step)
    ranges = _get_sample_ranges(terrain, camera, directions)
    heights, steepest = _scan_ground(terrain, camera, azimuths, ranges)

    horizontal = np.maximum(np.hypot(directions[:, 0], directions[:, 1]), _MIN_HORIZONTAL)
    slopes = directions[:, 2] / horizontal

    # Offset each direction's slopes into a band of its own: one sorted array.
    band = 3.0 * _SLOPE_LIMIT
    keys = (steepest + np.arange(len(azimuths))[:, None] * band).ravel()
    wanted = np.clip(slopes, 1.0 - _SLOPE_LIMIT, _SLOPE_LIMIT) + rows * band
    first = np.searchsorted(keys, wanted) - rows * len(ranges)

    distances = np.full(len(directions), np.inf)
    hit = np.flatnonzero(first < len(ranges))
    sample, row, slope = first[hit], rows[hit], slopes[hit]
    # The ray's height above the ground at the samples either side of the hit.
    eye_z = camera.position[2]
    above = eye_z + slope * ranges[sample - 1] - heights[row, sample - 1]
    below = eye_z + slope * ranges[sample] - heights[row, sample]
    # Already under the ground that the near plane cuts away: the hit is where
    # the ground starts being drawn.
    fraction = np.where(above > 0.0, above / np.where(above > 0.0, above - below, 1.0), 1.0)
    distances[hit] = (ranges[sample - 1] + fraction * ranges[1]) / horizontal[hit]
    return distances


def _get_ray_azimuths(
    forward: np.ndarray, directions: np.ndarray, azimuth_step: float
) -> tuple[np.ndarray, np.ndarray]:
    """The compass directions to scan, and which one each ray uses.

    Args:
        forward: (3,) camera forward; angles are measured from it, so a normal
            view doesn't straddle the +/-180 degree seam.
        directions: (N, 3) ray directions.
        azimuth_step: Largest spacing between scanned directions, in radians.

    Returns:
        (A,) directions in radians counterclockwise from east, and (N,) indices
        into them.
    """
    heading = math.atan2(forward[1], forward[0])
    offsets = np.arctan2(directions[:, 1], directions[:, 0]) - heading
    offsets = (offsets + np.pi) % (2.0 * np.pi) - np.pi
    lowest, span = offsets.min(), np.ptp(offsets)
    steps = math.ceil(span / azimuth_step)
    if steps == 0:
        return np.array([heading + lowest]), np.zeros(len(directions), dtype=np.int64)
    rows = np.rint((offsets - lowest) / span * steps).astype(np.int64)
    return heading + lowest + np.arange(steps + 1) * span / steps, rows


def _get_sample_ranges(terrain: Terrain, camera: Camera, directions: np.ndarray) -> np.ndarray:
    """Evenly spaced horizontal distances to sample the ground at, starting at 0.

    Args:
        terrain: The ground.
        camera: Camera the rays start from.
        directions: (N, 3) unit ray directions.

    Returns:
        (S,) distances in meters, no more than half a grid cell apart, reaching
        the far plane or the grid's farthest corner.
    """
    rows, cols = terrain.heights.shape
    low = np.array(terrain.origin)
    high = low + np.array([cols - 1, rows - 1]) * terrain.spacing
    eye_xy = camera.position[:2]
    to_corner = np.linalg.norm(np.maximum(np.abs(low - eye_xy), np.abs(high - eye_xy)))
    # Rays off the view axis meet the far plane later than the axis does.
    widest = max(float((directions @ camera.get_forward()).min()), 0.1)
    reach = min(float(to_corner), camera.far / widest)
    count = max(math.ceil(reach / (terrain.spacing / 2.0)), _MIN_SAMPLES)
    return np.linspace(0.0, reach, count + 1)


def _scan_ground(
    terrain: Terrain, camera: Camera, azimuths: np.ndarray, ranges: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Ground heights outward along each direction, and the steepest slope so far.

    Args:
        terrain: The ground.
        camera: Camera the slopes are measured from.
        azimuths: (A,) directions in radians counterclockwise from east.
        ranges: (S,) horizontal distances, starting at 0.

    Returns:
        (A, S) heights in meters, and (A, S) running maximum slope of the ground
        the camera draws.
    """
    rows, cols = terrain.heights.shape
    grid_size = np.array([cols - 1, rows - 1]) * terrain.spacing
    forward = camera.get_forward()
    heights = np.empty((len(azimuths), len(ranges)))
    steepest = np.empty_like(heights)
    for start in range(0, len(azimuths), _DIRECTIONS_PER_BLOCK):
        block = slice(start, start + _DIRECTIONS_PER_BLOCK)
        headings = np.stack([np.cos(azimuths[block]), np.sin(azimuths[block])], axis=1)
        offsets = headings[:, None, :] * ranges[None, :, None]
        xy = camera.position[:2] + offsets
        z = terrain.get_heights(xy.reshape(-1, 2)).reshape(xy.shape[:2])
        rise = z - camera.position[2]

        depth = offsets @ forward[:2] + rise * forward[2]
        from_corner = xy - np.array(terrain.origin)
        on_grid = ((from_corner >= 0.0) & (from_corner <= grid_size)).all(axis=2)
        drawn = on_grid & (depth >= camera.near) & (depth <= camera.far)
        drawn[:, 0] = False  # the point under the camera has no slope

        slope = rise / np.maximum(ranges, _MIN_HORIZONTAL)
        slope = np.clip(np.where(drawn, slope, -_SLOPE_LIMIT), -_SLOPE_LIMIT, _SLOPE_LIMIT)
        heights[block] = z
        steepest[block] = np.maximum.accumulate(slope, axis=1)
    return heights, steepest
