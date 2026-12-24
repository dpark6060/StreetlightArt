"""Universal light source data model consumed by the renderer."""

import typing as t
from dataclasses import dataclass, field

import numpy as np

from .illumination import IlluminationModel


@dataclass(frozen=True)
class LightTag:
    """Where a light came from, so its config can be re-applied without re-placing it.

    Attributes:
        kind: "streetlight", "parking", "sign", "storefront", or "wall". Car
            lights are untagged; they are reached through Scene.car_pairs.
        group: Streetlight pool group: the StreetLightConfig attribute name
            (e.g. "highway", "residential").
        pool: Index into that group's pool-entry list, or -1.
        road: Index in Scene.road_segments of the road a streetlight stands
            on, or -1. On a bridge the light stands on that road's deck.
    """

    kind: str
    group: str = ""
    pool: int = -1
    road: int = -1


@dataclass
class LightSource:
    """A single light source in 3D ENU space.

    This is the sole light interface the renderer sees. Higher-level
    objects (streetlights, cars, storefront signs) are all reduced to
    LightSource instances before rendering. The renderer does not know
    what kind of object produced a given LightSource.

    Attributes:
        position: 3-element array of (x, y, z) coordinates in local ENU
            metres. Origin is the scene midpoint as set by the camera.
        color: Light emission colour as an (R, G, B) tuple with values
            in [0, 255].
        brightness: Relative intensity scalar. 1.0 is "normal"; values
            above 1.0 produce a brighter light. Renderer interprets the
            scale.
        size: Physical radius of the emitting surface in metres. Used to
            set the core glow disc size.
        glow_radius: Radius of the atmospheric glow halo around the
            light, in metres. Larger values spread the bloom further.
        illumination_intensity: Strength of ground illumination, in
            [0, 1]. 0.0 means no ground brightening; 1.0 means full
            contribution from this light. Shared by both pool models.
        illumination: The ground-pool model — ``BeamIllumination`` for
            pole lights, ``ConeIllumination`` for authored cone pools, or
            ``None`` for lights that cast no ground pool (taillights, etc.).
        emits_core: When False, the light contributes ground illumination
            only — the light passes draw no core dot or glow halo for it.
            Used by illumination-carrier lights such as the per-car
            headlight cone.
        tag: Provenance used by the GPU light table (see LightTag).
    """

    position: np.ndarray
    color: t.Tuple[int, int, int]
    brightness: float
    size: float
    glow_radius: float
    illumination_intensity: float
    illumination: IlluminationModel = None
    emits_core: bool = True
    tag: t.Optional[LightTag] = field(default=None, compare=False)
