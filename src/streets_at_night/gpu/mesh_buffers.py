"""Turn buildings with a mesh into the wall and roof arrays the city shaders draw.

A wall shader pixel finds its window from a wall record and its distance along
that wall, so the upright triangles of a mesh are first sorted into walls: the
triangles of one building in one plane. Every other triangle is roof.
"""

import typing as t

import numpy as np

# Triangles whose normal is this close to level are walls.
_WALL_NORMAL_Z: float = 0.02
# Triangles of one wall differ less than this in direction (rad) and position (m).
_SAME_ANGLE: float = 0.01
_SAME_PLANE_M: float = 0.05


def split_meshes(
    meshes: t.Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pool the triangles of several meshes and tell walls from roofs.

    Args:
        meshes: One (T, 3, 3) triangle array per building.

    Returns:
        ((T, 3, 3) all triangles, (T,) mesh each belongs to, (T,) True for
        walls, (T, 3) unit normals).
    """
    triangles = np.concatenate([np.zeros((0, 3, 3)), *meshes])
    owner = np.repeat(np.arange(len(meshes)), [len(mesh) for mesh in meshes])
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return triangles, owner, np.abs(normals[:, 2]) < _WALL_NORMAL_Z, normals


def find_walls(
    triangles: np.ndarray, owner: np.ndarray, normals: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Group upright triangles into walls.

    Args:
        triangles: (T, 3, 3) upright triangles facing outward.
        owner: (T,) building of each.
        normals: (T, 3) unit normals.

    Returns:
        ((T,) wall of each triangle, (T, 3) distance of each corner along its
        wall, (W,) wall lengths, (W,) index of one triangle of each wall).
    """
    # The odd offset puts the wrap-around away from walls facing due west.
    angle = np.mod(np.arctan2(normals[:, 1], normals[:, 0]) + 0.1234, 2.0 * np.pi)
    order = np.lexsort((angle, owner))
    direction = _number_runs(owner[order], angle[order], _SAME_ANGLE)
    direction = _scatter(direction, order)

    # Every triangle of a direction is measured with the same normal.
    _, first = np.unique(direction, return_index=True)
    normal = normals[first[direction], :2]
    normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    # Measured from a corner of the building, which keeps the numbers small.
    _, first_of_owner = np.unique(owner, return_index=True)
    corner = triangles[first_of_owner[np.searchsorted(owner[first_of_owner], owner)], 0, :2]
    local = triangles[..., :2] - corner[:, None, :]
    depth = np.einsum("tcd,td->tc", local, normal).mean(axis=1)
    order = np.lexsort((depth, direction))
    wall = _scatter(_number_runs(direction[order], depth[order], _SAME_PLANE_M), order)

    along = np.stack([-normal[:, 1], normal[:, 0]], axis=1)
    distance = np.einsum("tcd,td->tc", local, along)
    count = int(wall.max()) + 1 if len(wall) else 0
    start = np.full(count, np.inf)
    end = np.full(count, -np.inf)
    np.minimum.at(start, wall, distance.min(axis=1))
    np.maximum.at(end, wall, distance.max(axis=1))
    _, sample = np.unique(wall, return_index=True)
    return wall, distance - start[wall][:, None], end - start, sample


def _number_runs(group: np.ndarray, value: np.ndarray, gap: float) -> np.ndarray:
    """Number sorted rows, starting a new number at a new group or a jump in value."""
    if len(group) == 0:
        return np.zeros(0, dtype=np.int64)
    new = (np.diff(group) != 0) | (np.diff(value) > gap)
    return np.concatenate([[0], np.cumsum(new)])


def _scatter(values: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Put values of sorted rows back in the rows' own order."""
    out = np.empty_like(values)
    out[order] = values
    return out
