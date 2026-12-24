# Radical
"""Tests for streets_at_night.placement.building_parts: solids from OSM building parts."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import box

from streets_at_night.camera.coordinates import create_transformer
from streets_at_night.placement.building_parts import build_part_meshes, shape_part


def _get_volume(mesh: np.ndarray) -> float:
    """Volume of a closed solid whose triangles face outward."""
    return float(np.einsum("ti,ti->t", mesh[:, 0], np.cross(mesh[:, 1], mesh[:, 2])).sum() / 6.0)


def test_shape_part_in_the_air_is_a_closed_box():
    # Act
    mesh = shape_part(box(0, 0, 10, 20), 150.0, 156.0)

    # Assert: an underside too, and everything facing out
    assert (mesh[..., 2].min(), mesh[..., 2].max()) == (150.0, 156.0)
    assert _get_volume(mesh) == pytest.approx(10 * 20 * 6)


def test_shape_part_pointed_roof_narrows_to_its_middle():
    # Act: walls to 6 m, then a pyramid
    mesh = shape_part(box(0, 0, 10, 10), 3.0, 12.0, rise=6.0)

    # Assert
    np.testing.assert_allclose(np.unique(mesh[mesh[..., 2] == 12.0], axis=0), [[5.0, 5.0, 12.0]])
    assert _get_volume(mesh) == pytest.approx(100 * 3 + 100 * 6 / 3)


def test_shape_part_dome_is_fuller_than_a_cone():
    # Arrange
    circle = shapely.Point(0, 0).buffer(10.0)

    # Act
    cone, dome = (_get_volume(shape_part(circle, 5.0, 15.0, 10.0, d)) for d in (False, True))

    # Assert: a half ball holds twice what the cone in it does
    assert dome == pytest.approx(2.0 * cone, rel=0.1)


def test_build_part_meshes_reads_the_tags():
    # Arrange: a saucer whose roof is tagged taller than it is, a floor count, and two to skip
    transformer = create_transformer(47.62, -122.35)
    area = box(-122.3501, 47.6199, -122.3499, 47.6201)
    parts = gpd.GeoDataFrame({
        "building:part": ["yes", "yes", "no", "yes"],
        "height": ["161 m", None, "50", None],
        "min_height": ["158", None, None, None],
        "building:levels": [None, "4", None, None],
        "roof:shape": ["pyramidal", None, None, None],
        "roof:height": ["8", None, None, None],
    }, geometry=[area] * 4, crs="EPSG:4326")

    # Act
    outlines, meshes = build_part_meshes(parts, transformer)

    # Assert
    spans = [(m[..., 2].min(), m[..., 2].max()) for m in meshes]
    np.testing.assert_allclose(spans, [(158.0, 161.0), (0.0, 14.0)])
    assert outlines[0].area == pytest.approx(15.0 * 22.2, rel=0.02)
    np.testing.assert_allclose(np.asarray(outlines[0].centroid.coords[0]), 0.0, atol=0.5)
