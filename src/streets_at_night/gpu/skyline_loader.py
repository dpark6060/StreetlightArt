"""Load real buildings in the background, wherever Studio's view is centered."""

import dataclasses
import functools
import threading
import time
import typing as t
from pathlib import Path

import numpy as np

from ..camera.coordinates import create_transformer
from ..config.paths import compute_origin
from ..config.schema import SceneConfig
from ..data.osm_loader import load_building_parts
from ..models.building import Building
from ..placement.skyline import Skyline
from ..scene_loader import bounds_to_bbox

# The view's center has to move this share of the radius before more is loaded.
_MOVE_SHARE: float = 0.25
# Lidar arrives a few tiles at a time; new shapes are drawn at most this often,
# because each time rebuilds the city's geometry (s).
_PUBLISH_EVERY_S: float = 15.0


@dataclasses.dataclass(frozen=True)
class LoadProgress:
    """How far a step of a load is; ``total`` is 0 while that isn't known."""

    label: str
    done: int = 0
    total: int = 0


class SkylineLoader:
    """Keeps a Skyline loaded around a moving point, one background load at a time.

    A load has three steps: the 3D models, then landmarks mapped in parts on OSM,
    then lidar for the buildings both lack. What has arrived is handed over along
    the way, and a load whose point was left behind gives way to the next one.
    """

    def __init__(self, scene: t.Any, config: SceneConfig, cache_dir: Path) -> None:
        """Nothing is loaded until ``follow`` is called with the skyline on.

        Args:
            scene: The scene whose buildings get replaced.
            config (SceneConfig): Working config, read on every call.
            cache_dir (Path): Region cache directory.
        """
        self._scene = scene
        self._config = config
        self._cache_dir = cache_dir
        self._skyline: t.Optional[Skyline] = None
        self._thread: t.Optional[threading.Thread] = None
        self._loaded_at: t.Optional[tuple] = None  # (center, radius, lidar) of the last load
        self._arrived: t.Optional[Skyline] = None  # a snapshot of what is loaded
        self._told: t.Optional[Skyline] = None     # what follow() last reported
        self._is_outdated = False
        self._progress: t.Optional[LoadProgress] = None
        self.error = ""  # why the last load failed

    @property
    def progress(self) -> t.Optional[LoadProgress]:
        """The step being loaded; None when idle or while the skyline is off."""
        return self._progress if self._config.skyline.enabled else None

    def follow(self, center: np.ndarray) -> bool:
        """Start loading around a point if it is far enough from the last one.

        Args:
            center (np.ndarray): (x, y, ...) the point in ENU meters.

        Returns:
            bool: True when buildings arrived since the last call.
        """
        settings = self._config.skyline
        if not settings.enabled or self._config.buildings is None:
            return False
        arrived = self._arrived
        has_news, self._told = arrived is not self._told, arrived
        is_idle = self._thread is None or not self._thread.is_alive()
        self._is_outdated = self._is_away(center)
        if is_idle and self._is_outdated:
            self._is_outdated = False
            request = (np.array(center[:2], dtype=float), settings.radius_km * 1000.0,
                       settings.lidar)
            self._loaded_at = request
            self._thread = threading.Thread(target=self._load, args=request, daemon=True)
            self._thread.start()
        return has_news

    def get_buildings(self, config: SceneConfig) -> t.List[Building]:
        """The buildings to draw for a config: the scene's own while the skyline is off."""
        settings, arrived = config.skyline, self._arrived
        if not settings.enabled or arrived is None:
            return self._scene.buildings
        return arrived.get_buildings(settings.lidar, settings.min_height_m)

    def _is_away(self, center: np.ndarray) -> bool:
        """True when what is loaded doesn't fit the point or the settings any more."""
        if self._loaded_at is None:
            return True
        loaded, radius, lidar = self._loaded_at
        settings = self._config.skyline
        moved = float(np.hypot(*(np.asarray(center[:2]) - loaded)))
        return (
            moved > _MOVE_SHARE * radius or settings.radius_km * 1000.0 > radius
            or (settings.lidar and not lidar)
        )

    def _load(self, center: np.ndarray, radius_m: float, lidar: bool) -> None:
        """Load around a point (runs on its own thread)."""
        self.error = ""
        try:
            self._tell("Loading 3D buildings")
            if self._skyline is None:
                transformer = create_transformer(*compute_origin(self._config))
                self._skyline = Skyline(self._scene.buildings, transformer, self._cache_dir)
            if self._skyline.load_models(
                center, radius_m, functools.partial(self._tell, "Loading 3D buildings")
            ):
                self._publish()
            self._tell("Loading landmarks")
            if _add_parts(self._skyline, self._config, self._cache_dir):
                self._publish()
            if lidar:
                self._tell("Measuring buildings from lidar")
                self._measure(center, radius_m)
        except Exception as exc:  # noqa: BLE001 - shown in the status bar
            self.error = f"3D buildings failed: {exc}"
        finally:
            self._progress = None

    def _tell(self, label: str, done: int = 0, total: int = 0) -> None:
        """Set the progress that the status bar shows."""
        self._progress = LoadProgress(label, done, total)

    def _measure(self, center: np.ndarray, radius_m: float) -> None:
        """Shape buildings from lidar until done or the view has moved on."""
        is_unseen = False
        last = time.monotonic()
        tell = functools.partial(self._tell, "Measuring buildings from lidar")
        for changed in self._skyline.load_lidar(center, radius_m, tell):
            is_unseen |= changed
            if is_unseen and time.monotonic() - last > _PUBLISH_EVERY_S:
                self._publish()
                is_unseen, last = False, time.monotonic()
            if self._is_outdated:
                break
        if is_unseen:
            self._publish()

    def _publish(self) -> None:
        """Hand over what is loaded so far."""
        self._arrived = self._skyline.take_snapshot()


def _add_parts(skyline: Skyline, config: SceneConfig, cache_dir: Path) -> bool:
    """Shape the landmarks OSM has parts for; True when there were new ones.

    A failed download leaves them to lidar until the next load.
    """
    parts = load_building_parts(bounds_to_bbox(config.bounds), cache_dir)
    return parts is not None and skyline.add_parts(parts)


def load_skyline(
    scene: t.Any, config: SceneConfig, center: t.Sequence[float], cache_dir: Path
) -> t.List[Building]:
    """The buildings to draw around a point, waiting for the downloads.

    Args:
        scene: Built scene.
        config (SceneConfig): Its config.
        center (Sequence[float]): (x, y, ...) ENU meters.
        cache_dir (Path): Region cache directory.

    Returns:
        list[Building]: The scene's own buildings while the skyline is off.

    Raises:
        OSError: A download failed.
    """
    settings = config.skyline
    if not settings.enabled or config.buildings is None:
        return scene.buildings
    skyline = Skyline(scene.buildings, create_transformer(*compute_origin(config)), cache_dir)
    skyline.load_models(center, settings.radius_km * 1000.0)
    _add_parts(skyline, config, cache_dir)
    if settings.lidar:
        for _ in skyline.load_lidar(center, settings.radius_km * 1000.0):
            pass
    return skyline.get_buildings(settings.lidar, settings.min_height_m)
