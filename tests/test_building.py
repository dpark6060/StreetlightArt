# Radical
"""Unit tests for streets_at_night.models.building."""

import numpy as np
import pytest

from streets_at_night.models.building import Building

_SQUARE = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])


def test_building_init_stores_all_fields():
    """Every constructor field is kept as given."""
    # Act
    building = Building(
        footprint=_SQUARE, height=6.5, building_kind="retail", window_seed=1,
        zone_class="commercial",
    )

    # Assert
    assert np.array_equal(building.footprint, _SQUARE)
    assert building.height == 6.5
    assert building.building_kind == "retail"
    assert building.window_seed == 1
    assert building.zone_class == "commercial"


def test_building_centroid_is_footprint_mean():
    """Distance culling reads the precomputed centroid, so it must be the vertex mean."""
    # Act
    building = Building(
        footprint=_SQUARE, height=6.5, building_kind="retail", window_seed=1,
        zone_class="commercial",
    )

    # Assert
    assert np.array_equal(building.centroid, np.array([5.0, 5.0]))


def test_building_unknown_zone_class_raises():
    """A misspelled class would silently get no window style, so it is rejected."""
    # Act & Assert
    with pytest.raises(ValueError, match="zone_class"):
        Building(
            footprint=_SQUARE, height=6.5, building_kind="retail", window_seed=1,
            zone_class="office",
        )
