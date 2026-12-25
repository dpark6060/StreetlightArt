"""Studio's View > Camera panel: where the live camera is, as fields that also move it."""

import math
import typing as t

from imgui_bundle import imgui

from ..camera.coordinates import CoordinateTransformer, feet_to_meters, meters_to_feet
from ..config.schema import SceneConfig
from .orbit_camera import PITCH_MAX_DEG, OrbitCamera, OrbitView
from .ui.registry import PanelEntry

# Size of the - and + steps on coordinates, plain and with Ctrl held (degrees).
_STEP_DEG: float = 0.001
_FAST_STEP_DEG: float = 0.01
# Altitude changes by this share of itself per pixel dragged, and at least 1 ft.
_ALTITUDE_DRAG_SHARE: float = 0.005
_FOV_RANGE_DEG: tuple[float, float] = (10.0, 120.0)

_ENTER_TIP: str = " Type a value and press Enter, or use - and +."


class CameraPanel:
    """Shows the orbit camera's place and angles every frame and applies edits to it."""

    def __init__(
        self, orbit: OrbitCamera, transformer: CoordinateTransformer, reach_m: float
    ) -> None:
        """Bind the panel to a camera.

        Args:
            orbit: The live camera, moved in place.
            transformer: ENU <-> WGS84 converter of the scene.
            reach_m: Coordinates farther than this from the scene's origin are refused.
        """
        self._orbit = orbit
        self._transformer = transformer
        self._reach_m = reach_m
        self._opened_view: OrbitView | None = None
        self._problem = ""
        self.entry = PanelEntry((), "Camera", self._draw, self._revert)

    def track_open(self, is_open: bool) -> None:
        """Remember the view when the panel opens, for Revert; call every frame.

        Args:
            is_open: True while the panel is open.
        """
        if not is_open:
            self._opened_view = None
            self._problem = ""
        elif self._opened_view is None:
            self._opened_view = self._orbit.get_view()

    def _draw(self, config: SceneConfig) -> list[str]:
        """The panel's rows. The camera isn't config, so there is no work to report."""
        orbit = self._orbit
        imgui.separator_text("Camera position")
        self._draw_place(
            "camera", orbit.eye_position(), orbit.move_eye_to,
            "Moves the whole view, keeping its direction.",
        )
        altitude = meters_to_feet(float(orbit.eye_position()[2]))
        speed = max(1.0, abs(altitude) * _ALTITUDE_DRAG_SHARE)
        changed, new = imgui.drag_float("Altitude (ft)", altitude, speed, format="%.0f")
        imgui.set_item_tooltip(
            "Height above sea level (above the ground with terrain off). The camera keeps "
            "looking at the same spot. Drag, or Cmd+click to type."
        )
        if changed:
            orbit.set_altitude(feet_to_meters(new))
        imgui.same_line()
        imgui.text_disabled(f"{orbit.get_height_above_ground():,.0f} m from ground")

        imgui.separator_text("Looking at")
        if orbit.is_looking_at_ground():
            self._draw_place(
                "target", orbit.get_view_center(), orbit.move_center_to,
                "The ground in the middle of the view. Moves the whole view there.",
            )
        else:
            imgui.text_disabled("Sky")

        imgui.separator_text("Direction")
        changed, new = imgui.slider_float("Heading (deg)", orbit.heading_deg, 0.0, 360.0, "%.1f")
        imgui.set_item_tooltip("Compass direction: 0 north, 90 east. Swings around the middle of the view.")
        if changed:
            orbit.set_heading(new)
        changed, new = imgui.slider_float(
            "Tilt down (deg)", orbit.tilt_deg, -PITCH_MAX_DEG, PITCH_MAX_DEG, "%.1f")
        imgui.set_item_tooltip(
            "0 is the horizon, above 0 looks down, below 0 looks up. The camera turns "
            "where it stands.")
        if changed:
            orbit.set_tilt(new)
        changed, new = imgui.slider_float("Field of view (deg)", orbit.fov_deg, *_FOV_RANGE_DEG, "%.0f")
        imgui.set_item_tooltip("Smaller is a longer lens.")
        if changed:
            orbit.fov_deg = min(max(new, _FOV_RANGE_DEG[0]), _FOV_RANGE_DEG[1])
        if self._problem:
            imgui.text_wrapped(self._problem)
        return []

    def _draw_place(
        self, imgui_id: str, point: t.Any, move: t.Callable[[float, float], None], tooltip: str
    ) -> None:
        """Latitude and longitude of an ENU point; an edit calls move with its new x, y."""
        lat, lon, _ = self._transformer.enu_to_wgs84(*(float(v) for v in point))
        imgui.push_id(imgui_id)
        # Applied on Enter: half a typed number is a place far away.
        flags = imgui.InputTextFlags_.enter_returns_true
        lat_changed, lat = imgui.input_double(
            "Latitude", lat, _STEP_DEG, _FAST_STEP_DEG, "%.6f", flags)
        imgui.set_item_tooltip(tooltip + _ENTER_TIP)
        lon_changed, lon = imgui.input_double(
            "Longitude", lon, _STEP_DEG, _FAST_STEP_DEG, "%.6f", flags)
        imgui.set_item_tooltip(tooltip + _ENTER_TIP)
        imgui.pop_id()
        if lat_changed or lon_changed:
            self._go_to(lat, lon, move)

    def _go_to(self, lat: float, lon: float, move: t.Callable[[float, float], None]) -> None:
        """Move to a coordinate, unless it is out of the scene's reach."""
        x, y = (float(v) for v in self._transformer.wgs84_to_enu(lat, lon, 0.0)[:2])
        # Written so that a NaN or infinity from an impossible coordinate is refused too.
        if not math.hypot(x, y) <= self._reach_m:
            self._problem = f"{lat:.4f}, {lon:.4f} is outside this city's scene."
            return
        self._problem = ""
        move(x, y)

    def _revert(self, config: SceneConfig, saved: SceneConfig) -> list[str]:
        """Go back to the view the panel was opened on."""
        if self._opened_view is not None:
            self._orbit.set_view(self._opened_view)
        return []
