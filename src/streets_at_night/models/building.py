"""Building data model — extruded footprint geometry for mass and window rendering."""

from dataclasses import dataclass, field

import numpy as np

# Building classes; each window style applies to one (WindowStyle.base).
ZONE_CLASSES: tuple[str, ...] = ("residential", "commercial")


@dataclass
class Building:
    """A single building footprint with a resolved height and window seed.

    Data container only. Wall/roof extrusion and window-grid derivation
    happen at render time (see rendering/building_pass.py, Phase B/C) — the
    ``window_seed`` is stored here so window layout is reproducible without
    materializing per-window objects for every building in the scene.

    Attributes:
        footprint: (N, 2) ENU exterior ring in meters, CCW winding, with no
            closing duplicate vertex.
        height: Building height in meters, resolved from OSM tags or a
            per-type default (see placement.building_builder).
        building_kind: Raw OSM ``building`` tag value (e.g. "house",
            "retail"), used for stats/debug and height-default lookup.
        window_seed: Per-building seed for reproducible window layout.
        zone_class: "residential" or "commercial"; with the height, picks the
            building's window style (see placement.building_builder).
        centroid: (2,) ENU mean of the footprint vertices, precomputed once
            so the render's per-frame distance culling doesn't recompute it.
            Excluded from equality/repr (numpy array; derived data).
    """

    footprint: np.ndarray
    height: float
    building_kind: str
    window_seed: int
    zone_class: str
    centroid: np.ndarray = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        """Check the zone class and precompute the footprint centroid.

        Raises:
            ValueError: ``zone_class`` is not a known class.
        """
        if self.zone_class not in ZONE_CLASSES:
            raise ValueError(f"zone_class {self.zone_class!r} is not one of {ZONE_CLASSES}")
        self.centroid = self.footprint.mean(axis=0)
