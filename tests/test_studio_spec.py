# Radical
"""Tests for the Studio panel spec and master-edit semantics (no GPU, no window)."""

import copy

import pytest

from streets_at_night.config.defaults import DEFAULTS
from streets_at_night.config.schema import SceneConfig
from streets_at_night.config.serde import dataclass_from_dict
from streets_at_night.config.ui_meta import GEOMETRY, LIGHTS, PLACEMENT, RENDER, WINDOWS
from streets_at_night.gpu.studio_controls import apply_edit, read_values, revert_section
from streets_at_night.gpu.studio_spec import build_sections, get_value, max_work


@pytest.fixture
def config() -> SceneConfig:
    """Return a SceneConfig built from project defaults."""
    return dataclass_from_dict(SceneConfig, DEFAULTS)


def _section(sections, group, title):
    """The section with this group (submenu) and title.

    Args:
        sections: Sections from build_sections.
        group: Submenu name, e.g. a road class.
        title: Section title.

    Returns:
        Section: The match.
    """
    return next(s for s in sections if (s.group, s.title) == (group, title))


def test_build_sections_every_field_resolves_on_every_target(config):
    # Act
    sections = build_sections(config)

    # Assert
    for section in sections:
        for field in section.fields:
            for target in section.targets:
                get_value(target, field.attr)
                if field.attr_max:
                    get_value(target, field.attr_max)


def test_build_sections_has_master_and_pools_per_streetlight_class(config):
    # Act
    found = [(s.category, s.group, s.title) for s in build_sections(config)]

    # Assert — default highway has two pools, so a master plus both pools
    assert ("Streetlights", "Highway", "All pools") in found
    assert ("Streetlights", "Highway", "Pool 0") in found
    assert ("Streetlights", "Highway", "Pool 1") in found


def test_build_sections_no_empty_panels(config):
    """Each section is a menu item; one with no fields would open an empty panel."""
    # Arrange — highway down to one pool plus an unlit share
    highway = config.lights.streetlights.highway
    highway[1].profile = None

    # Act
    sections = build_sections(config)

    # Assert
    assert all(section.fields for section in sections)
    highway_titles = [s.title for s in sections if s.group == "Highway"]
    assert highway_titles == ["Unlit share", "Pool 0"]


def test_master_edit_writes_only_the_edited_field_to_every_pool(config):
    # Arrange
    sections = build_sections(config)
    master = _section(sections, "Highway", "All pools")
    beam = next(f for f in master.fields if f.attr == "profile.beam_angle_deg")
    before = copy.deepcopy([e.profile for e in master.targets])

    # Act
    apply_edit(master, beam, 120.0)

    # Assert
    for entry, old in zip(master.targets, before):
        assert entry.profile.beam_angle_deg == 120.0
        assert entry.profile.color_temp_k == old.color_temp_k
        assert entry.profile.height_min == old.height_min


def test_master_range_edit_sets_min_and_max_on_every_pool(config):
    # Arrange
    master = _section(build_sections(config), "Highway", "All pools")
    height = next(f for f in master.fields if f.attr == "profile.height_min")

    # Act
    apply_edit(master, height, (9.0, 11.0))

    # Assert
    assert all(e.profile.height_min == 9.0 and e.profile.height_max == 11.0 for e in master.targets)


def test_read_values_reports_mixed_when_pools_differ(config):
    # Arrange — default highway pools differ in color temperature
    master = _section(build_sections(config), "Highway", "All pools")
    kelvin = next(f for f in master.fields if f.attr == "profile.color_temp_k")

    # Act
    values, mixed = read_values(master, kelvin)

    # Assert
    assert mixed
    assert len(values) == len(master.targets)


def test_read_values_not_mixed_after_master_edit(config):
    # Arrange
    master = _section(build_sections(config), "Highway", "All pools")
    kelvin = next(f for f in master.fields if f.attr == "profile.color_temp_k")

    # Act
    apply_edit(master, kelvin, 3000.0)
    _, mixed = read_values(master, kelvin)

    # Assert
    assert not mixed


def test_pool_section_edit_leaves_other_pools_alone(config):
    # Arrange
    sections = build_sections(config)
    pool0 = _section(sections, "Highway", "Pool 0")
    pool1 = _section(sections, "Highway", "Pool 1")
    beam = next(f for f in pool0.fields if f.attr == "profile.beam_angle_deg")
    other = pool1.targets[0].profile.beam_angle_deg

    # Act
    apply_edit(pool0, beam, 99.0)

    # Assert
    assert pool0.targets[0].profile.beam_angle_deg == 99.0
    assert pool1.targets[0].profile.beam_angle_deg == other


def test_revert_section_master_restores_each_pool_its_own_value(config):
    """Reverting All pools brings back each pool's own value, not one shared value."""
    # Arrange
    saved_config = copy.deepcopy(config)
    master = _section(build_sections(config), "Highway", "All pools")
    kelvin = next(f for f in master.fields if f.attr == "profile.color_temp_k")
    apply_edit(master, kelvin, 3000.0)

    # Act
    works = revert_section(master, _section(build_sections(saved_config), "Highway", "All pools"))

    # Assert
    restored = [e.profile.color_temp_k for e in master.targets]
    saved = [e.profile.color_temp_k for e in saved_config.lights.streetlights.highway[:2]]
    assert restored == saved
    assert works == [kelvin.work]


def test_revert_section_restores_range_min_and_max(config):
    # Arrange
    saved_config = copy.deepcopy(config)
    pool0 = _section(build_sections(config), "Highway", "Pool 0")
    height = next(f for f in pool0.fields if f.attr == "profile.height_min")
    apply_edit(pool0, height, (1.0, 2.0))

    # Act
    revert_section(pool0, _section(build_sections(saved_config), "Highway", "Pool 0"))

    # Assert
    saved_profile = saved_config.lights.streetlights.highway[0].profile
    assert pool0.targets[0].profile.height_min == saved_profile.height_min
    assert pool0.targets[0].profile.height_max == saved_profile.height_max


def test_revert_section_unchanged_reports_no_work(config):
    """An untouched panel's Revert must not trigger a re-place or rebuild."""
    # Arrange
    saved_config = copy.deepcopy(config)
    section = _section(build_sections(config), "", "Atmosphere")

    # Act
    works = revert_section(section, _section(build_sections(saved_config), "", "Atmosphere"))

    # Assert
    assert works == []


def test_spacing_and_palettes_require_placement(config):
    # Act
    sections = build_sections(config)

    # Assert
    for section in sections:
        for field in section.fields:
            if "spacing" in field.attr or field.control == "palette" or "density" in field.attr:
                assert field.work == PLACEMENT, field.attr


def test_max_work_picks_heaviest():
    # Act / Assert
    assert max_work([RENDER, LIGHTS]) == LIGHTS
    assert max_work([LIGHTS, GEOMETRY, PLACEMENT]) == GEOMETRY
    assert max_work([]) is None


def test_max_work_windows_between_lights_and_placement():
    """A window-table rebuild outranks a light re-eval but not a re-placement."""
    # Act / Assert
    assert max_work([LIGHTS, WINDOWS, RENDER]) == WINDOWS
    assert max_work([WINDOWS, PLACEMENT]) == PLACEMENT
