"""Orbit camera for tune and Studio: rotate, pan, and zoom around a ground pivot."""

import math
from dataclasses import dataclass, field

import numpy as np

from ..camera.camera import Camera
from ..models.terrain import Terrain
from ..rendering.terrain_raycast import get_terrain_distances

# Degrees of rotation per pixel of mouse drag.
_ROTATE_DEG_PER_PX: float = 0.3

# Pitch is kept off the horizon and off straight-down, where yaw degenerates.
_PITCH_MIN_DEG: float = 2.0
_PITCH_MAX_DEG: float = 89.0

# Distance multiplier per scroll notch, and the allowed zoom range in meters.
_ZOOM_STEP: float = 1.1
_DISTANCE_MIN_M: float = 2.0
_DISTANCE_MAX_M: float = 1500.0

# Default view: from the south, low enough that the first pole's light,
# the person, and the car are all in frame.
_DEFAULT_PIVOT: tuple = (8.0, 2.0, 0.0)
_DEFAULT_YAW_DEG: float = -70.0
_DEFAULT_PITCH_DEG: float = 15.0
_DEFAULT_DISTANCE_M: float = 45.0


@dataclass
class OrbitCamera:
    """Camera that orbits a pivot point on the ground plane.

    Attributes:
        pivot: (3,) ENU point the camera looks at and orbits around.
        yaw_deg: Heading of the camera *from* the pivot, counterclockwise from
            east (0 = camera east of the pivot looking west).
        pitch_deg: Elevation angle of the camera above the ground plane.
        distance: Camera distance from the pivot in meters.
        fov_deg: Horizontal field of view in degrees.
        near: Near clip distance in meters.
        far: Far clip distance in meters.
        min_distance: Closest zoom in meters.
        max_distance: Farthest zoom in meters.
    """

    pivot: np.ndarray = field(default_factory=lambda: np.array(_DEFAULT_PIVOT))
    yaw_deg: float = _DEFAULT_YAW_DEG
    pitch_deg: float = _DEFAULT_PITCH_DEG
    distance: float = _DEFAULT_DISTANCE_M
    fov_deg: float = 60.0
    near: float = 0.1
    far: float = 2000.0
    min_distance: float = _DISTANCE_MIN_M
    max_distance: float = _DISTANCE_MAX_M
    # Ground to stay above (None = flat), and how far above it the eye stays:
    # the near plane distance, so the ground below the eye isn't cut away, or
    # less while an eye that started lower hasn't climbed that high yet.
    _terrain: Terrain | None = field(default=None, init=False, repr=False)
    _eye_clearance: float = field(default=0.0, init=False, repr=False)

    @classmethod
    def from_camera(cls, camera: Camera, min_distance: float, max_distance: float) -> "OrbitCamera":
        """Build an orbit that reproduces a look-at camera, pivoting on its target.

        Args:
            camera (Camera): Camera to start from.
            min_distance (float): Closest zoom in meters.
            max_distance (float): Farthest zoom in meters.

        Returns:
            OrbitCamera: Orbit whose eye and target match the camera's.
        """
        orbit = cls(
            fov_deg=camera.fov_deg,
            near=camera.near,
            far=camera.far,
            min_distance=min_distance,
            max_distance=max_distance,
        )
        orbit._aim(camera.position, camera.target)
        return orbit

    def set_terrain(self, terrain: Terrain) -> None:
        """Stand the orbit on new ground, keeping the current view.

        The pivot becomes the ground at the center of the view, so orbiting and
        zooming work on what is seen there. An eye inside the ground is lifted
        above it, still looking at the old pivot; that is the only case where
        the view changes. Flat ground sets no limits and keeps the pivot.

        Args:
            terrain (Terrain): The ground under the scene.
        """
        if terrain.is_flat:
            if self._terrain is not None:
                # A hill may be holding the eye above where the angles put it.
                eye = self.eye_position()
                self._terrain = None
                self._aim(eye, self.pivot)
            return
        eye = self.eye_position()
        self._terrain = terrain
        height = eye[2] - self._ground_height(eye)
        # An eye that starts closer than the near plane isn't moved; its
        # clearance grows as it climbs (_raise_clearance).
        self._eye_clearance = min(height, self.near) if height > 0.0 else self.near
        eye[2] = max(eye[2], self._ground_height(eye) + self._eye_clearance)
        self._aim(eye, self._find_view_center(eye))

    def _raise_clearance(self) -> None:
        """Hold the eye to the height it has reached, up to the near plane distance.

        Called after every move. It never lowers the clearance and never moves
        the eye, so a low opening view climbs out without a jump.
        """
        if self._terrain is None or self._eye_clearance >= self.near:
            return
        eye = self.eye_position()
        height = eye[2] - self._ground_height(eye)
        self._eye_clearance = max(self._eye_clearance, min(height, self.near))

    def _aim(self, eye: np.ndarray, pivot: np.ndarray) -> None:
        """Set the pivot, angles and distance that put the camera at eye.

        Args:
            eye (np.ndarray): (3,) camera position.
            pivot (np.ndarray): (3,) point to look at and orbit.
        """
        offset = np.asarray(eye, dtype=float) - np.asarray(pivot, dtype=float)
        self.distance = float(np.linalg.norm(offset))
        self.pivot = np.array(pivot, dtype=float)
        self.yaw_deg = math.degrees(math.atan2(offset[1], offset[0])) % 360.0
        self.pitch_deg = math.degrees(math.asin(offset[2] / self.distance))

    def _find_view_center(self, eye: np.ndarray) -> np.ndarray:
        """The ground an eye looking at the pivot sees at the center of the view.

        Args:
            eye (np.ndarray): (3,) camera position.

        Returns:
            np.ndarray: (3,) ground point; the pivot itself when there is no
            ground there within the zoom limits.
        """
        camera = Camera(eye, self.pivot, self.fov_deg, 1.0, self.near, self.far)
        forward = camera.get_forward()
        distance = get_terrain_distances(self._terrain, camera, forward[None, :], 1.0)[0]
        if not self.min_distance <= distance <= self.max_distance:
            return self.pivot
        return eye + forward * distance

    def _ground_height(self, point: np.ndarray) -> float:
        """Terrain height under a point, in meters."""
        return float(self._terrain.get_heights(point[None, :2])[0])

    def eye_position(self) -> np.ndarray:
        """Return the camera position in ENU meters.

        Over terrain, where the orbit would pass through a hill the eye rides
        over it instead.

        Returns:
            np.ndarray: (3,) camera position.
        """
        yaw = math.radians(self.yaw_deg)
        pitch = math.radians(self.pitch_deg)
        offset = np.array([
            math.cos(pitch) * math.cos(yaw),
            math.cos(pitch) * math.sin(yaw),
            math.sin(pitch),
        ])
        eye = self.pivot + offset * self.distance
        if self._terrain is not None:
            eye[2] = max(eye[2], self._ground_height(eye) + self._eye_clearance)
        return eye

    def rotate(self, dx_px: float, dy_px: float) -> None:
        """Orbit around the pivot from a mouse drag.

        Dragging right swings the camera to the right around the pivot;
        dragging down raises the camera.

        Args:
            dx_px (float): Horizontal drag in pixels.
            dy_px (float): Vertical drag in pixels (screen y grows downward).
        """
        self.yaw_deg = (self.yaw_deg - dx_px * _ROTATE_DEG_PER_PX) % 360.0
        pitch = self.pitch_deg + dy_px * _ROTATE_DEG_PER_PX
        self.pitch_deg = min(max(pitch, _PITCH_MIN_DEG), _PITCH_MAX_DEG)
        self._raise_clearance()

    def pan(self, dx_px: float, dy_px: float, viewport_width_px: int) -> None:
        """Slide the pivot across the ground so the scene follows the mouse.

        Movement is scaled so a point at the pivot's depth tracks the cursor.
        Over terrain the pivot rises and falls with the ground.

        Args:
            dx_px (float): Horizontal drag in pixels.
            dy_px (float): Vertical drag in pixels (screen y grows downward).
            viewport_width_px (int): Viewport width in pixels.
        """
        meters_per_px = (
            2.0 * self.distance * math.tan(math.radians(self.fov_deg) / 2.0)
            / max(viewport_width_px, 1)
        )
        yaw = math.radians(self.yaw_deg)
        # Ground-plane right and away-from-camera directions.
        right = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        away = np.array([-math.cos(yaw), -math.sin(yaw), 0.0])
        moved = self.pivot + (-dx_px * right + dy_px * away) * meters_per_px
        if self._terrain is not None:
            moved[2] += self._ground_height(moved) - self._ground_height(self.pivot)
        self.pivot = moved
        self._raise_clearance()

    def zoom(self, notches: float) -> None:
        """Move toward (positive) or away from (negative) the pivot.

        Args:
            notches (float): Scroll amount; each notch scales distance by 10%.
        """
        distance = self.distance / (_ZOOM_STEP ** notches)
        self.distance = min(max(distance, self.min_distance), self.max_distance)
        self._raise_clearance()

    def reset(self) -> None:
        """Restore the default view of the person, car, and first pole."""
        self.pivot = np.array(_DEFAULT_PIVOT)
        self.yaw_deg = _DEFAULT_YAW_DEG
        self.pitch_deg = _DEFAULT_PITCH_DEG
        self.distance = _DEFAULT_DISTANCE_M

    def to_camera(self, aspect_ratio: float) -> Camera:
        """Build the renderer's Camera for the current orbit state.

        Args:
            aspect_ratio (float): Viewport width / height.

        Returns:
            Camera: Camera at the orbit position looking at the pivot.
        """
        return Camera(
            position=self.eye_position(),
            target=self.pivot.copy(),
            fov_deg=self.fov_deg,
            aspect_ratio=aspect_ratio,
            near=self.near,
            far=self.far,
        )
