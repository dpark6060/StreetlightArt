"""Building mass render pass — extruded building walls, roofs, and windows.

Draws opaque wall and roof polygons for each visible building footprint into
the backend's sRGB substrate (via ``backend.draw_polygon``) — this part is
purely geometry, no emissive light. Lit windows are a separate additive step
within the same pass: they reuse the camera-facing wall quads computed for
the mass render, lay out each wall's window grid from the building's row in
the window table (``rendering.window_table``), light-test and color each cell
with the same hash draws as the GPU, and accumulate emission straight into a
float32 linear buffer via ``backend.add_linear`` — no bloom, no ground pool,
just an emissive rectangle the compositor's tone map rolls off naturally.
"""

import math
import typing as t
from dataclasses import dataclass

import numpy as np

from ..camera.camera import Camera
from ..camera.projection import clip_polygon_to_near_plane, project_points, project_points_full
from ..config.schema import FloatRange, WindowConfig
from ..utils.colors import hex_to_rgb, kelvin_to_rgb
from .backend import RenderBackend
from .color_space import srgb255_to_linear
from .light_pass import MIN_GLOW_RADIUS_PX
from .raycast import GroundHit, visible_ground_aabb
from .render_utils import compute_focal_length
from .window_table import (
    BuildingKeys,
    WindowTable,
    build_window_table,
    get_wall_columns,
    get_window_draws,
)

if t.TYPE_CHECKING:
    from ..models.building import Building
    from ..scene.scene import Scene
    from .building_light import BuildingSurfaces

# Fixed pseudo-moon direction (2D, XY) used to shade wall faces relative to
# each other. Not a real light source — purely a cosmetic face-separation cue.
_MOON_DIRECTION_2D: np.ndarray = np.array([0.7071067811865476, 0.7071067811865476])

# Minimum on-screen roof bounding-box size (in either dimension) required to
# bother drawing a building at all.
_MIN_ROOF_PIXELS: float = 2.0

# Minimum number of vertices required to draw a projected face polygon.
_MIN_POLYGON_VERTICES: int = 3

# How far outward along the wall normal a window's corners are inset, so the
# window rectangle doesn't sit exactly coplanar with the wall fill.
_WINDOW_NORMAL_INSET_M: float = 0.05

# Beyond this camera distance, windows always use the single-pixel sub-pixel
# accumulation path, regardless of their projected screen size. Windows widened
# by pitch fill don't: a band drawn as points breaks up into dots.
_WINDOW_SUBPIXEL_DISTANCE_M: float = 2000.0

# A projected window quad whose screen-space bounding box is smaller than
# this in both dimensions is accumulated as a single sub-pixel point instead
# of a rasterized rectangle.
_WINDOW_SUBPIXEL_PIXEL_THRESHOLD: float = 1.0

# A window edge that rises less than this within a pixel column counts as level
# (dividing by its rise would lose precision).
_LEVEL_EDGE_PX: float = 1e-6


@dataclass
class FacingWall:
    """One camera-facing wall edge of a building, precomputed once per frame.

    Shared by the wall-fill draw step and the window placement step so the
    backface-cull math (an expensive-ish per-edge computation across
    potentially thousands of buildings) runs exactly once per wall.

    Attributes:
        edge_index: Index of the footprint edge this wall was built from.
        p0: (2,) edge start point in ENU meters.
        p1: (2,) edge end point in ENU meters.
        normal: (2,) outward unit normal of the wall.
    """

    edge_index: int
    p0: np.ndarray
    p1: np.ndarray
    normal: np.ndarray


@dataclass
class WindowCell:
    """One window's world-space rectangle and its grid position on its wall.

    Attributes:
        corners: Four (3,) world-space points on the wall plane, in order
            bottom-left, bottom-right, top-right, top-left.
        row: Window row (floor), 0 at the bottom.
        col: Window column along the wall.
    """

    corners: t.List[np.ndarray]
    row: int
    col: int


def render_buildings(
    scene: "Scene",
    camera: Camera,
    backend: RenderBackend,
    gbuffer: t.Optional[GroundHit] = None,
    surfaces: t.Optional["BuildingSurfaces"] = None,
) -> t.Dict[str, t.Any]:
    """Render visible building volumes as extruded wall and roof polygons.

    Queries the scene's building spatial index against the camera's visible
    ground footprint, drops buildings beyond the configured max distance,
    sorts the remainder back-to-front by footprint-centroid camera distance,
    then draws each building's camera-facing walls and roof.

    Args:
        scene (Scene): The world scene with the building spatial index built.
        camera (Camera): Camera used for culling and projection.
        backend (RenderBackend): Target render surface.
        gbuffer (GroundHit | None): Shared per-pixel ground raycast buffer.
            Not used for mass rendering in this phase; accepted so this pass
            has the same signature as the other export passes and can share
            the pipeline's cached G-buffer.
        surfaces (BuildingSurfaces | None): Records which face each pixel
            shows, for ``building_light``. None skips that.

    Returns:
        dict[str, Any]: {"buildings_drawn": int} — number of buildings for
        which at least the roof was drawn.
    """
    building_config = getattr(scene.config, "buildings", None)
    if building_config is None or not building_config.enabled:
        return {"buildings_drawn": 0}

    candidates = _get_visible_buildings(scene, camera, building_config.building_max_distance_m)
    if not candidates:
        return {"buildings_drawn": 0}

    view_matrix = camera.get_view_matrix()
    proj_matrix = camera.get_projection_matrix()
    width, height = backend.get_surface_size()
    wall_color = hex_to_rgb(building_config.wall_color)
    roof_color = hex_to_rgb(building_config.roof_color)

    atmosphere = getattr(scene.config, "atmosphere", None)
    falloff_m = atmosphere.falloff_distance if atmosphere is not None else 0.0
    windows = getattr(scene.config, "windows", None)
    table = None
    if windows is not None:
        table = build_window_table(
            BuildingKeys.from_buildings([building for building, _ in candidates]), windows
        )

    focal_length = compute_focal_length(camera, width)
    drawn = 0
    window_buffer: t.Optional[np.ndarray] = None
    glow_scratch: t.Optional[np.ndarray] = None
    windows_drawn = 0
    for index, (building, distance) in enumerate(candidates):
        facing_walls = _get_facing_walls(building, camera)
        was_drawn = _draw_building(
            building,
            facing_walls,
            view_matrix,
            proj_matrix,
            camera.near,
            width,
            height,
            wall_color,
            roof_color,
            building_config.face_shade_strength,
            backend,
            surfaces,
        )
        if not was_drawn:
            continue
        drawn += 1

        if table is None or distance > windows.max_distance_m:
            continue
        if window_buffer is None:
            window_buffer = np.zeros((height, width, 3), dtype=np.float32)
        # Extinction uses true 3D camera distance (matches every other light,
        # which uses render_utils.camera_distance). The XY `distance` above is
        # kept for culling/sort/subpixel; only the extinction factor changes.
        distance_3d = math.hypot(distance, float(camera.position[2]))
        extinction = _get_window_extinction(distance_3d, windows.extinction_strength, falloff_m)
        # Window height, not width: it doesn't foreshorten when the wall turns away.
        window_px = float(table.height[index]) / distance_3d * focal_length
        glow_fade = get_window_glow_fade(window_px, windows.glow_fade_px)
        glow_px = get_window_glow_px(windows.glow_m, distance_3d, focal_length, glow_fade)
        if glow_px == 0.0:
            windows_drawn += _accumulate_building_windows(
                table, index, facing_walls, distance, view_matrix, proj_matrix, width, height,
                window_buffer, extinction,
            )
            continue
        # Glow scales with distance, so each glowing building is blurred on
        # its own: accumulate into a scratch buffer, blur just its screen box.
        if glow_scratch is None:
            glow_scratch = np.zeros_like(window_buffer)
        windows_drawn += _accumulate_building_windows(
            table, index, facing_walls, distance, view_matrix, proj_matrix, width, height,
            glow_scratch, extinction,
        )
        _blur_building_windows(
            building, view_matrix, proj_matrix, width, height, glow_px, glow_scratch, window_buffer,
        )

    if window_buffer is not None and windows_drawn > 0:
        backend.add_linear(window_buffer)

    return {"buildings_drawn": drawn}


def _get_visible_buildings(
    scene: "Scene",
    camera: Camera,
    max_distance_m: float,
) -> t.List[t.Tuple["Building", float]]:
    """Query, distance-cull, and back-to-front sort visible buildings.

    Args:
        scene (Scene): The world scene with the building spatial index built.
        camera (Camera): Camera used for the visible-ground query and
            distance culling.
        max_distance_m (float): Buildings farther than this from the camera
            (in the XY plane) are dropped.

    Returns:
        list[tuple[Building, float]]: (building, distance) pairs sorted
        farthest-first (painter's algorithm draw order).
    """
    min_x, min_y, max_x, max_y = visible_ground_aabb(camera)
    candidates = scene.get_buildings_in_rect(min_x, min_y, max_x, max_y)
    if not candidates:
        return []

    # Vectorize the centroid-distance cull and sort over all candidates rather
    # than computing footprint.mean + norm per building in Python. Centroids are
    # precomputed on each Building, so this is one array gather + one norm.
    cam_xy = camera.position[:2]
    centroids = np.array([building.centroid for building in candidates])
    distances = np.linalg.norm(centroids - cam_xy, axis=1)

    in_range = np.nonzero(distances <= max_distance_m)[0]
    # Stable descending sort (farthest first) so ties keep candidate order,
    # matching Python's stable list.sort(reverse=True) painter ordering.
    order = in_range[np.argsort(-distances[in_range], kind="stable")]
    return [(candidates[i], float(distances[i])) for i in order]


def _draw_building(
    building: "Building",
    facing_walls: t.List[FacingWall],
    view_matrix: np.ndarray,
    proj_matrix: np.ndarray,
    near: float,
    width: int,
    height: int,
    wall_color: t.Tuple[int, int, int],
    roof_color: t.Tuple[int, int, int],
    shade_strength: float,
    backend: RenderBackend,
    surfaces: t.Optional["BuildingSurfaces"],
) -> bool:
    """Project and draw one building's walls and roof.

    Draws walls first, then the roof, matching the camera-above-roofline
    convention used throughout the plan. Skips the whole building if its
    projected roof bounding box is smaller than the tiny-building pixel
    threshold in both dimensions.

    Args:
        building (Building): The building to draw.
        facing_walls (list[FacingWall]): This building's camera-facing wall
            edges, already backface-culled.
        view_matrix (np.ndarray): (4, 4) view matrix.
        proj_matrix (np.ndarray): (4, 4) projection matrix.
        near (float): Camera near plane distance.
        width (int): Screen width in pixels.
        height (int): Screen height in pixels.
        wall_color (tuple[int, int, int]): Base wall RGB color.
        roof_color (tuple[int, int, int]): Roof RGB color.
        shade_strength (float): Per-face shading strength (0-1).
        backend (RenderBackend): Target render surface.
        surfaces (BuildingSurfaces | None): Also draws each face here.

    Returns:
        bool: True if the roof (and possibly walls) were drawn.
    """
    faces_3d = _build_building_faces(building, facing_walls)
    faces_screen = _project_faces(faces_3d, view_matrix, proj_matrix, near, width, height)

    roof_screen = faces_screen[0]
    if roof_screen is None:
        return False
    if _is_below_pixel_threshold(roof_screen):
        return False

    for wall, corners, wall_screen in zip(facing_walls, faces_3d[1:], faces_screen[1:]):
        if wall_screen is None:
            continue
        shade = get_face_shade(wall.normal, shade_strength)
        backend.draw_polygon(wall_screen, _apply_shade(wall_color, shade))
        if surfaces is not None:
            surfaces.add_face(wall_screen, corners, wall.normal)

    backend.draw_polygon(roof_screen, roof_color)
    if surfaces is not None:
        surfaces.add_face(roof_screen, faces_3d[0])
    return True


def _build_building_faces(
    building: "Building", facing_walls: t.List[FacingWall]
) -> t.List[np.ndarray]:
    """Build world-space vertex arrays for a building's roof and facing walls.

    The first entry is the roof ring (footprint at z = height); the rest are
    the camera-facing wall quads in ``facing_walls`` order. Vertex order within
    each face matches the earlier per-face builders, so the projected polygons
    fill identically — only the arrays are built in one place so the whole
    building can be projected in a single batch.

    Args:
        building (Building): The building whose faces to build.
        facing_walls (list[FacingWall]): This building's camera-facing wall
            edges, already backface-culled.

    Returns:
        list[np.ndarray]: [(N, 3) roof, (4, 3) wall, ...] world-space faces.
    """
    footprint = building.footprint
    height = building.height
    n = len(footprint)

    roof = np.empty((n, 3), dtype=float)
    roof[:, 0] = footprint[:, 0]
    roof[:, 1] = footprint[:, 1]
    roof[:, 2] = height
    faces: t.List[np.ndarray] = [roof]

    for wall in facing_walls:
        p0, p1 = wall.p0, wall.p1
        faces.append(
            np.array([
                [p0[0], p0[1], 0.0],
                [p1[0], p1[1], 0.0],
                [p1[0], p1[1], height],
                [p0[0], p0[1], height],
            ])
        )
    return faces


def _project_faces(
    faces_3d: t.List[np.ndarray],
    view_matrix: np.ndarray,
    proj_matrix: np.ndarray,
    near: float,
    width: int,
    height: int,
) -> t.List[t.Optional[t.List[t.Tuple[float, float]]]]:
    """Project every face of one building, batching when nothing crosses near.

    Fast path — when every vertex of every face is in front of the near plane
    (the common case for an aerial camera), near-plane clipping is a no-op, so
    all faces are projected in a single matmul and sliced back apart per face.
    Otherwise each face falls back to the per-face near-clip + project path,
    identical to the pre-batch behavior.

    Args:
        faces_3d (list[np.ndarray]): Per-face (K, 3) world-space vertex arrays.
        view_matrix (np.ndarray): (4, 4) view matrix.
        proj_matrix (np.ndarray): (4, 4) projection matrix.
        near (float): Camera near plane distance.
        width (int): Screen width in pixels.
        height (int): Screen height in pixels.

    Returns:
        list[list[tuple[float, float]] | None]: Screen-space vertices per face,
        aligned with ``faces_3d``; None where a face is behind near or
        degenerate after clipping.
    """
    all_vertices = np.concatenate(faces_3d, axis=0)
    cam_z = all_vertices @ view_matrix[2, :3] + view_matrix[2, 3]
    if not np.all(cam_z < -near):
        return [
            _project_face(list(face), view_matrix, proj_matrix, near, width, height)
            for face in faces_3d
        ]

    screen_coords, _, _ = project_points_full(
        all_vertices, view_matrix, proj_matrix, (width, height)
    )
    result: t.List[t.Optional[t.List[t.Tuple[float, float]]]] = []
    offset = 0
    for face in faces_3d:
        count = len(face)
        chunk = screen_coords[offset:offset + count]
        verts = [(float(x), float(y)) for x, y in chunk]
        # The all-inside Sutherland-Hodgman pass in clip_polygon_to_near_plane
        # (the slow path) emits vertices rotated left by one. Reproduce that
        # rotation so the polygon handed to draw_polygon is byte-for-byte the
        # same list the per-face path produced — PIL's fill can break boundary
        # ties differently for a different start vertex, so an identical
        # polygon in a different rotation is not pixel-identical.
        result.append(verts[1:] + verts[:1])
        offset += count
    return result


def _get_facing_walls(building: "Building", camera: Camera) -> t.List[FacingWall]:
    """Backface-cull a building's footprint edges against the camera.

    Computed once per building per frame and reused for both wall drawing
    and window placement, so the backface test runs exactly once per edge.

    Args:
        building (Building): The building whose footprint edges to test.
        camera (Camera): Camera used to determine which walls face it.

    Returns:
        list[FacingWall]: The subset of footprint edges that face the camera.
    """
    footprint = building.footprint
    n = len(footprint)
    cam_xy = camera.position[:2]

    facing_walls = []
    for i in range(n):
        p0 = footprint[i]
        p1 = footprint[(i + 1) % n]
        normal = _get_outward_normal(p0, p1)
        if _is_wall_facing_camera(normal, p0, p1, cam_xy):
            facing_walls.append(FacingWall(edge_index=i, p0=p0, p1=p1, normal=normal))

    return facing_walls


def get_all_walls(building: "Building") -> t.List[FacingWall]:
    """Return every footprint edge of a building as a wall, with no culling.

    For renderers that resolve visibility themselves (the GPU depth buffer).

    Args:
        building (Building): The building whose footprint edges to return.

    Returns:
        list[FacingWall]: One entry per footprint edge, in edge order.
    """
    footprint = building.footprint
    n = len(footprint)
    return [
        FacingWall(
            edge_index=i,
            p0=footprint[i],
            p1=footprint[(i + 1) % n],
            normal=_get_outward_normal(footprint[i], footprint[(i + 1) % n]),
        )
        for i in range(n)
    ]


def _get_outward_normal(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Compute the outward 2D unit normal of a CCW footprint edge.

    For a counter-clockwise ring, the outward normal of edge p0->p1 is the
    edge vector rotated -90 degrees (clockwise): normal = (dy, -dx).

    Args:
        p0 (np.ndarray): (2,) edge start point.
        p1 (np.ndarray): (2,) edge end point.

    Returns:
        np.ndarray: (2,) outward unit normal, or the zero vector if the edge
        is degenerate.
    """
    edge = p1 - p0
    normal = np.array([edge[1], -edge[0]])
    magnitude = np.linalg.norm(normal)
    if magnitude < 1e-9:
        return normal
    return normal / magnitude


def _is_wall_facing_camera(
    normal: np.ndarray, p0: np.ndarray, p1: np.ndarray, cam_xy: np.ndarray
) -> bool:
    """Check whether a wall faces the camera (i.e. is not backface-culled).

    A wall faces the camera when its outward normal points back toward the
    camera rather than away from it — equivalently, when
    dot(normal, wall_center - camera_xy) <= 0.

    Args:
        normal (np.ndarray): (2,) outward unit normal of the wall.
        p0 (np.ndarray): (2,) edge start point.
        p1 (np.ndarray): (2,) edge end point.
        cam_xy (np.ndarray): (2,) camera position projected to the XY plane.

    Returns:
        bool: True if the wall should be drawn (faces the camera).
    """
    wall_center = (p0 + p1) / 2.0
    return bool(np.dot(normal, wall_center - cam_xy) <= 0.0)


def get_face_shade(normal: np.ndarray, shade_strength: float) -> float:
    """Compute a face brightness multiplier from its outward normal.

    Faces pointing toward the fixed pseudo-moon direction are brightened
    relative to faces pointing away, giving adjacent walls visually distinct
    shading without a real light source.

    Args:
        normal (np.ndarray): (2,) outward unit normal of the face.
        shade_strength (float): Strength of the directional component (0-1).

    Returns:
        float: Brightness multiplier, in [1 - shade_strength, 1.0].
    """
    alignment = max(0.0, float(np.dot(normal, _MOON_DIRECTION_2D)))
    return (1.0 - shade_strength) + shade_strength * alignment


def _apply_shade(
    color: t.Tuple[int, int, int], shade: float
) -> t.Tuple[int, int, int]:
    """Scale an RGB color by a brightness multiplier, clamped to [0, 255].

    Args:
        color (tuple[int, int, int]): Base RGB color.
        shade (float): Brightness multiplier.

    Returns:
        tuple[int, int, int]: Shaded RGB color.
    """
    return tuple(int(max(0.0, min(255.0, channel * shade))) for channel in color)


def _project_face(
    vertices_3d: t.List[np.ndarray],
    view_matrix: np.ndarray,
    proj_matrix: np.ndarray,
    near: float,
    width: int,
    height: int,
) -> t.Optional[t.List[t.Tuple[float, float]]]:
    """Near-clip and project a face's world-space vertices to screen space.

    Every clipped vertex is in front of the camera by construction, so all
    projected vertices are returned — including ones that land off-screen.
    Both PIL and pygame clip polygon primitives to the surface themselves.

    Args:
        vertices_3d (list[np.ndarray]): World-space face vertices, no
            closing duplicate.
        view_matrix (np.ndarray): (4, 4) view matrix.
        proj_matrix (np.ndarray): (4, 4) projection matrix.
        near (float): Camera near plane distance.
        width (int): Screen width in pixels.
        height (int): Screen height in pixels.

    Returns:
        list[tuple[float, float]] | None: Screen-space vertices, or None if
        the face is fully behind the near plane or degenerate after clipping.
    """
    clipped = clip_polygon_to_near_plane(vertices_3d, view_matrix, near)
    if len(clipped) < _MIN_POLYGON_VERTICES:
        return None

    points_3d = np.stack(clipped, axis=0)
    screen_coords, _ = project_points(points_3d, view_matrix, proj_matrix, (width, height))
    return [(float(x), float(y)) for x, y in screen_coords]


def _is_below_pixel_threshold(screen_vertices: t.List[t.Tuple[float, float]]) -> bool:
    """Check whether a projected polygon's bounding box is too small to draw.

    Args:
        screen_vertices (list[tuple[float, float]]): Projected 2D vertices.

    Returns:
        bool: True if the bounding box is smaller than the minimum roof
        pixel threshold in both width and height.
    """
    xs = [x for x, _y in screen_vertices]
    ys = [y for _x, y in screen_vertices]
    bbox_width = max(xs) - min(xs)
    bbox_height = max(ys) - min(ys)
    return bbox_width < _MIN_ROOF_PIXELS and bbox_height < _MIN_ROOF_PIXELS


# ---------------------------------------------------------------------------
# Window grid derivation — pure geometry, no camera/rendering
# ---------------------------------------------------------------------------


def build_window_grid(
    p0: np.ndarray,
    p1: np.ndarray,
    normal: np.ndarray,
    table: WindowTable,
    building_index: int,
) -> t.List[WindowCell]:
    """Lay out the window cells of one wall of a building.

    Rows (floors) come from the building's row in the window table and are
    the same on every wall. Columns are spaced by the building's pitch inside
    its side margins, leftover centered. Walls too short for one column
    produce no cells.

    Args:
        p0 (np.ndarray): (2,) wall edge start point in ENU meters.
        p1 (np.ndarray): (2,) wall edge end point in ENU meters.
        normal (np.ndarray): (2,) outward unit normal of the wall.
        table (WindowTable): Window table holding the building.
        building_index (int): The building's index in ``table``.

    Returns:
        list[WindowCell]: One entry per window cell, rows outer, columns inner.
    """
    edge_vector = p1 - p0
    wall_width = float(np.linalg.norm(edge_vector))
    if wall_width < 1e-9:
        return []
    direction = edge_vector / wall_width

    b = building_index
    rows = int(table.rows[b])
    cols, col_base = get_wall_columns(table, b, wall_width)
    if rows < 1 or cols < 1:
        return []

    floor_height = float(table.floor_height[b])
    pitch = float(table.pitch[b])
    half_size = (float(table.width[b]) / 2.0, float(table.height[b]) / 2.0)
    cells = []
    for row in range(rows):
        z_center = float(table.row_base[b]) + floor_height * (row + 0.5)
        for col in range(cols):
            offset = col_base + pitch * (col + 0.5)
            corners = _build_window_corners(p0, direction, normal, offset, z_center, half_size)
            cells.append(WindowCell(corners=corners, row=row, col=col))
    return cells


def _build_window_corners(
    p0: np.ndarray,
    direction: np.ndarray,
    normal: np.ndarray,
    offset_along_wall: float,
    z_center: float,
    half_size: t.Tuple[float, float],
) -> t.List[np.ndarray]:
    """Build a window's four world-space corners on the wall plane.

    Args:
        p0 (np.ndarray): (2,) wall edge start point in ENU meters.
        direction (np.ndarray): (2,) unit vector from ``p0`` toward ``p1``.
        normal (np.ndarray): (2,) outward unit normal of the wall.
        offset_along_wall (float): Distance from ``p0`` to the window's
            horizontal center, in meters.
        z_center (float): Vertical center of the window, in meters.
        half_size (tuple[float, float]): Half the window's width and height.

    Returns:
        list[np.ndarray]: Four (3,) world-space corners, in order
        bottom-left, bottom-right, top-right, top-left.
    """
    half_width, half_height = half_size
    center_xy = p0 + direction * offset_along_wall + normal * _WINDOW_NORMAL_INSET_M
    left_xy = center_xy - direction * half_width
    right_xy = center_xy + direction * half_width

    return [
        np.array([left_xy[0], left_xy[1], z_center - half_height]),
        np.array([right_xy[0], right_xy[1], z_center - half_height]),
        np.array([right_xy[0], right_xy[1], z_center + half_height]),
        np.array([left_xy[0], left_xy[1], z_center + half_height]),
    ]


# ---------------------------------------------------------------------------
# Window lighting + emission accumulation
# ---------------------------------------------------------------------------


def _get_window_extinction(distance_m: float, strength: float, falloff_distance_m: float) -> float:
    """Compute the atmospheric extinction factor for a building's windows.

    Same exponential law as render_utils.apply_brightness_falloff, with a
    strength knob scaling the exponent: 0.0 disables extinction exactly,
    1.0 matches the attenuation applied to every other light core.

    Args:
        distance_m (float): True 3D camera distance to the building, in
            meters (includes camera height, not just the XY ground distance).
        strength (float): Extinction strength multiplier.
        falloff_distance_m (float): Atmosphere falloff distance in meters.

    Returns:
        float: Multiplier in (0, 1]; exactly 1.0 when strength is 0 or the
        falloff distance is non-positive.
    """
    if strength == 0.0 or falloff_distance_m <= 0.0:
        return 1.0
    return math.exp(-distance_m * strength / falloff_distance_m)


def _accumulate_building_windows(
    table: WindowTable,
    building_index: int,
    facing_walls: t.List[FacingWall],
    distance_m: float,
    view_matrix: np.ndarray,
    proj_matrix: np.ndarray,
    width: int,
    height: int,
    window_buffer: np.ndarray,
    extinction: float,
) -> int:
    """Lay out, light-test, and accumulate every lit window on a building.

    Args:
        table (WindowTable): Window table holding the building.
        building_index (int): The building's index in ``table``.
        facing_walls (list[FacingWall]): This building's camera-facing wall
            edges, already backface-culled.
        distance_m (float): Camera distance to the building's footprint
            centroid, in meters — beyond ``_WINDOW_SUBPIXEL_DISTANCE_M``
            windows use the sub-pixel accumulation path, unless pitch fill
            widened them.
        view_matrix (np.ndarray): (4, 4) view matrix.
        proj_matrix (np.ndarray): (4, 4) projection matrix.
        width (int): Screen width in pixels.
        height (int): Screen height in pixels.
        window_buffer (np.ndarray): Float32 (H, W, 3) linear buffer,
            modified in place.
        extinction (float): Distance-based brightness multiplier for this
            building's windows (1.0 = no attenuation).

    Returns:
        int: Number of windows that were lit and accumulated.
    """
    force_subpixel = distance_m >= _WINDOW_SUBPIXEL_DISTANCE_M
    saturation = float(table.saturation[building_index])
    is_widened = bool(table.is_widened[building_index])
    lit_count = 0
    for wall in facing_walls:
        for window in _get_lit_wall_windows(table, building_index, wall):
            linear_color = _get_window_linear_color(window.kelvin, saturation)
            if _accumulate_window_cell(
                window.cell, view_matrix, proj_matrix, width, height, linear_color,
                window.brightness * extinction, force_subpixel, window_buffer, is_widened,
            ):
                lit_count += 1

    return lit_count


@dataclass
class _LitCell:
    """A lit window cell with its drawn Kelvin and brightness."""

    cell: WindowCell
    kelvin: float
    brightness: float


def _get_lit_wall_windows(
    table: WindowTable, building_index: int, wall: FacingWall
) -> t.List[_LitCell]:
    """The lit windows on one wall, with their per-window color and brightness.

    Args:
        table (WindowTable): Window table holding the building.
        building_index (int): The building's index in ``table``.
        wall (FacingWall): The wall.

    Returns:
        list[_LitCell]: Lit cells only.
    """
    cells = build_window_grid(wall.p0, wall.p1, wall.normal, table, building_index)
    if not cells:
        return []
    draws = get_window_draws(
        table, building_index, wall.edge_index,
        np.array([cell.row for cell in cells]), np.array([cell.col for cell in cells]),
    )
    return [
        _LitCell(cell, float(kelvin), float(brightness))
        for cell, lit, kelvin, brightness in zip(
            cells, draws.lit, draws.kelvin, draws.brightness
        )
        if lit
    ]


@dataclass
class LitWindow:
    """One lit window's world-space quad and emission, before extinction.

    Attributes:
        corners: Four (3,) world-space corners, bottom-left, bottom-right,
            top-right, top-left.
        linear_color: Linear (R, G, B) window color.
        brightness: Linear brightness multiplier.
    """

    corners: t.List[np.ndarray]
    linear_color: t.Tuple[float, float, float]
    brightness: float


def get_lit_windows(building: "Building", windows: WindowConfig) -> t.List[LitWindow]:
    """Return every lit window on every wall of a building.

    Uses the same window table, grid, and hash draws as the window pass, so a
    window lit here is lit there with the same color. Extinction is left to
    the caller (it depends on the camera).

    Args:
        building (Building): The building whose windows to derive.
        windows (WindowConfig): Window config (styles).

    Returns:
        list[LitWindow]: Lit windows across all walls.
    """
    table = build_window_table(BuildingKeys.from_buildings([building]), windows)
    saturation = float(table.saturation[0])
    return [
        LitWindow(
            window.cell.corners,
            _get_window_linear_color(window.kelvin, saturation),
            window.brightness,
        )
        for wall in get_all_walls(building)
        for window in _get_lit_wall_windows(table, 0, wall)
    ]


def _accumulate_window_cell(
    cell: WindowCell,
    view_matrix: np.ndarray,
    proj_matrix: np.ndarray,
    width: int,
    height: int,
    linear_color: t.Tuple[float, float, float],
    brightness: float,
    force_subpixel: bool,
    window_buffer: np.ndarray,
    is_widened: bool,
) -> bool:
    """Project one lit window and accumulate its emission.

    Args:
        cell (WindowCell): The window's corners.
        view_matrix (np.ndarray): (4, 4) view matrix.
        proj_matrix (np.ndarray): (4, 4) projection matrix.
        width (int): Screen width in pixels.
        height (int): Screen height in pixels.
        linear_color (tuple[float, float, float]): Linear window color.
        brightness (float): Brightness after distance extinction.
        force_subpixel (bool): If True, always use the sub-pixel path
            regardless of the projected quad's screen size.
        window_buffer (np.ndarray): Float32 (H, W, 3) linear buffer,
            modified in place.
        is_widened (bool): Pitch fill widened this window, so it is drawn by
            exact coverage at every size and distance.

    Returns:
        bool: True if the window projected on screen and was accumulated.
    """
    screen_coords = _project_window(cell.corners, view_matrix, proj_matrix, width, height)
    if screen_coords is None:
        return False

    if is_widened:
        _accumulate_band_window(window_buffer, screen_coords, linear_color, brightness)
    elif force_subpixel or _is_window_subpixel(screen_coords):
        # Area-weighted: a window covering 0.1 px adds 0.1 px worth of light.
        centroid = screen_coords.mean(axis=0)
        energy = brightness * _get_quad_area_px(screen_coords)
        _accumulate_subpixel_window(window_buffer, centroid[0], centroid[1], linear_color, energy)
    else:
        _accumulate_window_rect(window_buffer, screen_coords, linear_color, brightness)

    return True


def _get_window_linear_color(kelvin: float, saturation: float) -> t.Tuple[float, float, float]:
    """Convert a window's color temperature to linear RGB.

    Args:
        kelvin (float): Color temperature.
        saturation (float): Color saturation.

    Returns:
        tuple[float, float, float]: Linear (R, G, B) each in [0, 1].
    """
    return srgb255_to_linear(kelvin_to_rgb(kelvin, saturation))


def _project_window(
    corners: t.List[np.ndarray],
    view_matrix: np.ndarray,
    proj_matrix: np.ndarray,
    width: int,
    height: int,
) -> t.Optional[np.ndarray]:
    """Project a window's four world-space corners to screen space.

    Unlike wall/roof faces, windows are not near-clipped — they are small
    enough, and already known to sit on an already-visible wall, that a
    simple in-front-of-camera check is sufficient.

    Args:
        corners (list[np.ndarray]): Four (3,) world-space corners.
        view_matrix (np.ndarray): (4, 4) view matrix.
        proj_matrix (np.ndarray): (4, 4) projection matrix.
        width (int): Screen width in pixels.
        height (int): Screen height in pixels.

    Returns:
        np.ndarray | None: (4, 2) screen-space corners, or None if any
        corner is behind the camera.
    """
    points_3d = np.stack(corners, axis=0)
    screen_coords, in_front_mask, _ = project_points_full(
        points_3d, view_matrix, proj_matrix, (width, height)
    )
    if not bool(np.all(in_front_mask)):
        return None
    return screen_coords


def _is_window_subpixel(screen_coords: np.ndarray) -> bool:
    """Check whether a projected window quad is smaller than one pixel.

    Args:
        screen_coords (np.ndarray): (4, 2) projected screen-space corners.

    Returns:
        bool: True if the bounding box is below threshold in both dimensions.
    """
    bbox_width = float(screen_coords[:, 0].max() - screen_coords[:, 0].min())
    bbox_height = float(screen_coords[:, 1].max() - screen_coords[:, 1].min())
    return (
        bbox_width < _WINDOW_SUBPIXEL_PIXEL_THRESHOLD
        and bbox_height < _WINDOW_SUBPIXEL_PIXEL_THRESHOLD
    )


def _get_quad_area_px(screen_coords: np.ndarray) -> float:
    """Screen-space area of a projected window quad (shoelace formula).

    Args:
        screen_coords (np.ndarray): (4, 2) projected corners, in winding order.

    Returns:
        float: Area in square pixels.
    """
    x = screen_coords[:, 0]
    y = screen_coords[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _accumulate_subpixel_window(
    buffer: np.ndarray,
    cx: float,
    cy: float,
    linear_color: t.Tuple[float, float, float],
    energy: float,
) -> None:
    """Add a single-pixel emissive point to the linear accumulation buffer.

    Used for windows whose projected size is below one pixel — the common
    case beyond a few kilometers — so distant buildings still sparkle
    instead of vanishing entirely to sub-pixel rounding. The caller weights
    ``energy`` by the window's projected area so total light is conserved.

    Args:
        buffer (np.ndarray): Float32 (H, W, 3) linear buffer, modified in place.
        cx (float): Screen-space center x.
        cy (float): Screen-space center y.
        linear_color (tuple[float, float, float]): Linear RGB color in [0, 1].
        energy (float): Linear brightness times projected area in pixels.
    """
    h, w, _ = buffer.shape
    xi = int(round(cx))
    yi = int(round(cy))
    if not (0 <= xi < w and 0 <= yi < h):
        return

    for c, channel_value in enumerate(linear_color):
        buffer[yi, xi, c] += channel_value * energy


def _accumulate_window_rect(
    buffer: np.ndarray,
    screen_coords: np.ndarray,
    linear_color: t.Tuple[float, float, float],
    brightness: float,
) -> None:
    """Add a flat-filled emissive rectangle to the linear accumulation buffer.

    Fills the screen-space bounding box of the projected window quad
    uniformly — windows are small enough on screen that an exact polygon
    rasterization isn't worth the cost.

    Args:
        buffer (np.ndarray): Float32 (H, W, 3) linear buffer, modified in place.
        screen_coords (np.ndarray): (4, 2) projected screen-space corners.
        linear_color (tuple[float, float, float]): Linear RGB color in [0, 1].
        brightness (float): Linear brightness multiplier.
    """
    h, w, _ = buffer.shape
    x1 = max(0, int(np.floor(screen_coords[:, 0].min())))
    x2 = min(w, int(np.ceil(screen_coords[:, 0].max())) + 1)
    y1 = max(0, int(np.floor(screen_coords[:, 1].min())))
    y2 = min(h, int(np.ceil(screen_coords[:, 1].max())) + 1)
    if x1 >= x2 or y1 >= y2:
        return

    for c, channel_value in enumerate(linear_color):
        buffer[y1:y2, x1:x2, c] += channel_value * brightness


def _accumulate_band_window(
    buffer: np.ndarray,
    screen_coords: np.ndarray,
    linear_color: t.Tuple[float, float, float],
    brightness: float,
) -> None:
    """Add a window that may touch its neighbors to the linear accumulation buffer.

    Each pixel gets the share of it the projected quad covers, so the light
    added equals the quad's area at any size and wall angle, and windows that
    touch add up to one even band. ``_accumulate_window_rect`` rounds outward
    and would draw a bright line at every joint.

    Args:
        buffer (np.ndarray): Float32 (H, W, 3) linear buffer, modified in place.
        screen_coords (np.ndarray): (4, 2) projected corners, in winding order.
        linear_color (tuple[float, float, float]): Linear RGB color in [0, 1].
        brightness (float): Linear brightness multiplier.
    """
    h, w, _ = buffer.shape
    x1, y1 = np.maximum(np.floor(screen_coords.min(axis=0)), 0).astype(int)
    x2, y2 = np.minimum(np.ceil(screen_coords.max(axis=0)), (w, h)).astype(int)
    if x1 >= x2 or y1 >= y2:
        return

    covered = _get_quad_coverage(screen_coords, np.arange(x1, x2), np.arange(y1, y2))
    buffer[y1:y2, x1:x2] += covered[:, :, None] * np.asarray(linear_color) * brightness


def _get_quad_coverage(
    quad: np.ndarray, columns: np.ndarray, rows: np.ndarray
) -> np.ndarray:
    """Exact share of each pixel a convex quad covers.

    Sums, over the quad's edges, the signed area each edge cuts off inside the
    pixel. The areas under the near and far edges cancel outside the quad.

    Args:
        quad (np.ndarray): (4, 2) screen-space corners, in winding order.
        columns (np.ndarray): (C,) consecutive pixel columns.
        rows (np.ndarray): (R,) consecutive pixel rows.

    Returns:
        np.ndarray: (R, C) coverage in [0, 1].
    """
    x0, y0 = quad.T[:, :, None]
    x1, y1 = np.roll(quad, -1, axis=0).T[:, :, None]
    run = x1 - x0
    slope = np.divide(y1 - y0, run, out=np.zeros_like(run), where=run != 0.0)
    # Where each edge enters and leaves each column, (edges, columns).
    enter = np.clip(x0, columns, columns + 1)
    leave = np.clip(x1, columns, columns + 1)
    # The edge's height at both ends, measured from each row, (edges, rows, columns).
    y_enter = (y0 + slope * (enter - x0))[:, None, :] - rows[:, None]
    y_leave = (y0 + slope * (leave - x0))[:, None, :] - rows[:, None]
    height = _get_mean_clamped(y_enter, y_leave)
    return np.abs((height * (leave - enter)[:, None, :]).sum(axis=0))


def _get_mean_clamped(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Mean of ``clip(v, 0, 1)`` as v runs evenly from start to end."""

    def integral(v: np.ndarray) -> np.ndarray:
        """Antiderivative of ``clip(v, 0, 1)``."""
        inside = np.clip(v, 0.0, 1.0)
        return inside * inside / 2.0 + np.maximum(v - 1.0, 0.0)

    span = end - start
    is_level = np.abs(span) < _LEVEL_EDGE_PX
    mean = (integral(end) - integral(start)) / np.where(is_level, 1.0, span)
    return np.where(is_level, np.clip((start + end) / 2.0, 0.0, 1.0), mean)


def get_window_glow_px(
    glow_m: float, distance_m: float, focal_length: float, fade: float
) -> float:
    """Project a building's window glow radius from meters to pixels.

    Same rule as light glows: the radius shrinks with distance, and a glow
    under ``MIN_GLOW_RADIUS_PX`` is dropped (after fading).

    Args:
        glow_m (float): Glow radius on the wall, in meters.
        distance_m (float): 3D camera distance to the building, in meters.
        focal_length (float): Focal length in pixels.
        fade (float): Share of the glow kept (``get_window_glow_fade``).

    Returns:
        float: Glow radius in pixels, or 0.0 when there is no glow.
    """
    if glow_m <= 0.0 or distance_m <= 0.0:
        return 0.0
    glow_px = glow_m / distance_m * focal_length * fade
    return glow_px if glow_px >= MIN_GLOW_RADIUS_PX else 0.0


def get_window_glow_fade(window_px: float, fade_px: FloatRange) -> float:
    """Share of the window glow kept for windows this many pixels tall on screen.

    Full glow up to ``fade_px.lo``, none from ``fade_px.hi``, linear between.
    Glow stands in for bloom around windows too small to resolve; a window big
    on screen reads as a sharp rectangle, as in photos.

    Args:
        window_px (float): Window height on screen, in pixels.
        fade_px (FloatRange): Heights where the fade starts and ends.

    Returns:
        float: Glow share in [0, 1].
    """
    if window_px >= fade_px.hi:
        return 0.0
    if window_px <= fade_px.lo:
        return 1.0
    return (fade_px.hi - window_px) / (fade_px.hi - fade_px.lo)


def _get_building_screen_box(
    building: "Building",
    view_matrix: np.ndarray,
    proj_matrix: np.ndarray,
    width: int,
    height: int,
) -> t.Tuple[int, int, int, int]:
    """Screen-space bounding box of a building's extruded footprint.

    Args:
        building (Building): The building.
        view_matrix (np.ndarray): (4, 4) view matrix.
        proj_matrix (np.ndarray): (4, 4) projection matrix.
        width (int): Screen width in pixels.
        height (int): Screen height in pixels.

    Returns:
        tuple[int, int, int, int]: (x0, y0, x1, y1), unclipped. The whole
        screen when any corner is behind the camera (the projected box of
        the remaining corners would not contain the building).
    """
    footprint = building.footprint
    base = np.column_stack([footprint, np.zeros(len(footprint))])
    top = np.column_stack([footprint, np.full(len(footprint), building.height)])
    screen, in_front, _ = project_points_full(
        np.vstack([base, top]), view_matrix, proj_matrix, (width, height)
    )
    if not bool(np.all(in_front)):
        return 0, 0, width, height
    x0, y0 = np.floor(screen.min(axis=0)).astype(int)
    x1, y1 = np.ceil(screen.max(axis=0)).astype(int) + 1
    return int(x0), int(y0), int(x1), int(y1)


def _blur_building_windows(
    building: "Building",
    view_matrix: np.ndarray,
    proj_matrix: np.ndarray,
    width: int,
    height: int,
    glow_px: float,
    scratch: np.ndarray,
    window_buffer: np.ndarray,
) -> None:
    """Blur one building's windows by its own glow radius into the window buffer.

    Only the building's screen box (grown by the kernel) is blurred, then
    added to ``window_buffer`` and cleared from ``scratch``. The zero margin
    makes the crop blur equal to a full-frame blur of the same windows.

    Args:
        building (Building): The building whose windows are in ``scratch``.
        view_matrix (np.ndarray): (4, 4) view matrix.
        proj_matrix (np.ndarray): (4, 4) projection matrix.
        width (int): Screen width in pixels.
        height (int): Screen height in pixels.
        glow_px (float): This building's glow radius in pixels (> 0).
        scratch (np.ndarray): Float32 (H, W, 3) buffer holding only this
            building's windows; zeroed in the blurred region on return.
        window_buffer (np.ndarray): Float32 (H, W, 3) buffer, added to.
    """
    margin = max(1, int(round(glow_px))) + 1
    x0, y0, x1, y1 = _get_building_screen_box(building, view_matrix, proj_matrix, width, height)
    x0, y0 = max(0, x0 - margin), max(0, y0 - margin)
    x1, y1 = min(width, x1 + margin), min(height, y1 + margin)
    if x0 >= x1 or y0 >= y1:
        return
    region = (slice(y0, y1), slice(x0, x1))
    window_buffer[region] += _apply_window_glow(scratch[region], glow_px)
    scratch[region] = 0.0


def _apply_window_glow(buffer: np.ndarray, glow_px: float) -> np.ndarray:
    """Optionally soften window emission with a small box blur.

    A subtle bloom softens lit windows into the atmosphere, giving a
    "diffuse through glass" look without per-window PSFs. Set
    ``glow_px <= 0`` to disable and keep windows as sharp emissive
    rectangles.

    Args:
        buffer (np.ndarray): Float32 (H, W, 3) linear buffer.
        glow_px (float): Blur radius in pixels; values <= 0 are a no-op.

    Returns:
        np.ndarray: The blurred buffer, or ``buffer`` unchanged if
        ``glow_px <= 0``.
    """
    if glow_px <= 0.0:
        return buffer

    kernel_size = max(1, int(round(glow_px))) * 2 + 1
    blurred = _box_blur_axis(buffer, kernel_size, axis=0)
    blurred = _box_blur_axis(blurred, kernel_size, axis=1)
    return blurred


def _box_blur_axis(buffer: np.ndarray, kernel_size: int, axis: int) -> np.ndarray:
    """Apply a 1D box blur of the given kernel size along one axis.

    Args:
        buffer (np.ndarray): Float32 (H, W, 3) linear buffer.
        kernel_size (int): Odd number of samples averaged per output pixel.
        axis (int): Axis to blur along (0 = rows, 1 = columns).

    Returns:
        np.ndarray: Float32 array, same shape as ``buffer``.
    """
    pad = kernel_size // 2
    pad_widths = [(0, 0)] * buffer.ndim
    pad_widths[axis] = (pad, pad)
    padded = np.pad(buffer, pad_widths, mode="edge")

    cumulative = np.cumsum(padded, axis=axis)
    zero_shape = list(cumulative.shape)
    zero_shape[axis] = 1
    cumulative = np.concatenate([np.zeros(zero_shape, dtype=cumulative.dtype), cumulative], axis=axis)

    hi = [slice(None)] * buffer.ndim
    lo = [slice(None)] * buffer.ndim
    hi[axis] = slice(kernel_size, kernel_size + buffer.shape[axis])
    lo[axis] = slice(0, buffer.shape[axis])
    summed = cumulative[tuple(hi)] - cumulative[tuple(lo)]
    return (summed / kernel_size).astype(np.float32)
