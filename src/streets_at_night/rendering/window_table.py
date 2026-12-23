"""Per-building and per-floor window values, evaluated from the ``[windows]`` config.

Both renderers read this table. Everything shared by a whole building (its
style, its picked window size and spacing, its slice of the style's colors) or
by a whole floor (its run's color and lit probability) is decided here, once
per config edit, in numpy. Only the per-window draws (lit, color jitter,
brightness) happen per window: ``get_window_draws`` on the CPU and
``cell_emission`` in ``gpu/shaders/city_buildings.wgsl``, from the same hash.

Rows are a property of the building (same on every wall), so a floor run wraps
the whole building. Columns depend on wall length and are worked out per wall
(``get_wall_columns``).
"""

from dataclasses import dataclass

import numpy as np

from ..config.schema import FloatRange, WindowConfig, WindowStyle
from ..models.building import Building
from .window_hash import rand01

# Second key part for per-building and per-run draws. Real wall edge indices
# (the second part of a window's key) never get this large.
BUILDING_KEY: int = 0xFFFFFFFF
RUN_KEY: int = 0xFFFFFFFE

# Per-window salts, shared with the WGSL cell_emission.
SALT_WINDOW_LIT: int = 1
SALT_WINDOW_KELVIN: int = 2
SALT_WINDOW_BRIGHTNESS: int = 3

# Per-building salts.
_SALT_FLOOR_HEIGHT = 10
_SALT_WIDTH = 11
_SALT_HEIGHT = 12
_SALT_PITCH = 13
_SALT_SIDE_MARGIN = 14
_SALT_SILL_MARGIN = 15
_SALT_ROOF_MARGIN = 16
_SALT_COLOR_CENTER = 17
_SALT_PITCH_FILL = 18

# Per-run salts.
_SALT_RUN_LENGTH = 30
_SALT_RUN_COLOR = 31
_SALT_RUN_LIT = 32


@dataclass(frozen=True)
class BuildingKeys:
    """The building facts the window table is a function of, as arrays.

    Static per scene, so a renderer builds this once and re-evaluates the
    table from it on every window config edit.

    Attributes:
        seed: (B,) uint32 window seeds.
        height: (B,) float64 building heights in meters.
        zone_class: (B,) str zone classes.
    """

    seed: np.ndarray
    height: np.ndarray
    zone_class: np.ndarray

    @classmethod
    def from_buildings(cls, buildings: list[Building]) -> "BuildingKeys":
        """Collect the keys of a building list, in list order."""
        return cls(
            seed=np.array([b.window_seed % 2**32 for b in buildings], dtype=np.uint32),
            height=np.array([b.height for b in buildings], dtype=np.float64),
            zone_class=np.array([b.zone_class for b in buildings], dtype=str),
        )


@dataclass(frozen=True)
class WindowTable:
    """Window values for B buildings with F window floors in total.

    Building ``b``'s floors are ``floor_start[b] : floor_start[b] + rows[b]``
    in the per-floor arrays, bottom floor first.

    Attributes:
        style_names: Style name for each style index.
        seed: (B,) uint32 window seeds (first part of every draw key).
        style_index: (B,) int32 index into ``style_names``.
        floor_height: (B,) float32 row pitch in meters.
        width: (B,) float32 window width in meters, with pitch fill applied
            (<= pitch).
        is_widened: (B,) bool, True where pitch fill made the windows wider
            than the building's ``width_m`` pick.
        height: (B,) float32 window height in meters (<= floor height).
        pitch: (B,) float32 distance between window centers along a wall.
        side_margin: (B,) float32 blank wall at each wall end.
        row_base: (B,) float32 height of the bottom of row 0's floor band.
        rows: (B,) int32 window rows on every wall.
        floor_start: (B,) int32 first floor's index in the per-floor arrays.
        jitter_k: (B,) float32 +/- per-window Kelvin deviation from the floor's.
        saturation: (B,) float32 color saturation.
        brightness_lo: (B,) float32 brightness range of lit windows.
        brightness_hi: (B,) float32.
        lit_fraction: (B,) float32 expected lit share (far-distance average).
        mean_kelvin: (B,) float32 mean floor Kelvin (far-distance average).
        floor_kelvin: (F,) float32 each floor's Kelvin.
        floor_lit_p: (F,) float32 each floor's window lit probability.
    """

    style_names: tuple[str, ...]
    seed: np.ndarray
    style_index: np.ndarray
    floor_height: np.ndarray
    width: np.ndarray
    is_widened: np.ndarray
    height: np.ndarray
    pitch: np.ndarray
    side_margin: np.ndarray
    row_base: np.ndarray
    rows: np.ndarray
    floor_start: np.ndarray
    jitter_k: np.ndarray
    saturation: np.ndarray
    brightness_lo: np.ndarray
    brightness_hi: np.ndarray
    lit_fraction: np.ndarray
    mean_kelvin: np.ndarray
    floor_kelvin: np.ndarray
    floor_lit_p: np.ndarray


@dataclass(frozen=True)
class WindowDraws:
    """Per-window results for a set of window cells on one wall.

    Attributes:
        lit: (N,) bool.
        kelvin: (N,) float32 color temperature.
        brightness: (N,) float32 linear brightness multiplier.
    """

    lit: np.ndarray
    kelvin: np.ndarray
    brightness: np.ndarray


def build_window_table(keys: BuildingKeys, windows: WindowConfig) -> WindowTable:
    """Evaluate every building's and floor's window values from the config.

    Deterministic per building seed and independent of building order, so a
    table over any subset of buildings agrees with one over all of them.

    Args:
        keys (BuildingKeys): The buildings.
        windows (WindowConfig): Window config (styles).

    Returns:
        WindowTable: The table.
    """
    names = tuple(windows.styles)
    styles = [windows.styles[name] for name in names]
    style_index = _get_style_index(keys, styles)
    seed = keys.seed

    def pick(get_range, salt: int) -> np.ndarray:
        return _pick(seed, style_index, [get_range(s) for s in styles], salt)

    def column(get_value) -> np.ndarray:
        return np.array([get_value(s) for s in styles], dtype=np.float64)[style_index]

    floor_height = pick(lambda s: s.floor_height_m, _SALT_FLOOR_HEIGHT)
    pitch = pick(lambda s: s.pitch_m, _SALT_PITCH)
    picked_width = pick(lambda s: s.width_m, _SALT_WIDTH)
    least_width = pick(lambda s: s.pitch_fill, _SALT_PITCH_FILL) * pitch
    width = np.minimum(np.maximum(picked_width, least_width), pitch)
    height = np.minimum(pick(lambda s: s.height_m, _SALT_HEIGHT), floor_height)
    side_margin = pick(lambda s: s.side_margin_m, _SALT_SIDE_MARGIN)
    sill_margin = pick(lambda s: s.sill_margin_m, _SALT_SILL_MARGIN)
    roof_margin = pick(lambda s: s.roof_margin_m, _SALT_ROOF_MARGIN)
    rows, row_base = _get_rows(keys.height, floor_height, height, sill_margin, roof_margin)

    slice_lo, slice_hi = _get_color_slices(seed, style_index, styles)
    lit_fraction = column(lambda s: s.lit_fraction)
    grouping = column(lambda s: s.floor_grouping).astype(bool)
    jitter_k = np.where(
        grouping, column(lambda s: s.window_color_jitter_k), (slice_hi - slice_lo) / 2.0
    )
    floor_start = (np.cumsum(rows) - rows).astype(np.int32)
    floor_kelvin, floor_lit_p = _get_floors(
        seed, rows, floor_start, grouping, slice_lo, slice_hi, lit_fraction,
        column(lambda s: s.floor_lit_correlation), styles, style_index,
    )
    mean_kelvin = _get_mean_kelvin(rows, floor_kelvin, (slice_lo + slice_hi) / 2.0)

    f32 = np.float32
    return WindowTable(
        style_names=names,
        seed=seed,
        style_index=style_index.astype(np.int32),
        floor_height=floor_height.astype(f32),
        width=width.astype(f32),
        is_widened=least_width > picked_width,
        height=height.astype(f32),
        pitch=pitch.astype(f32),
        side_margin=side_margin.astype(f32),
        row_base=row_base.astype(f32),
        rows=rows,
        floor_start=floor_start,
        jitter_k=jitter_k.astype(f32),
        saturation=column(lambda s: s.saturation).astype(f32),
        brightness_lo=column(lambda s: s.brightness.lo).astype(f32),
        brightness_hi=column(lambda s: s.brightness.hi).astype(f32),
        lit_fraction=lit_fraction.astype(f32),
        mean_kelvin=mean_kelvin.astype(f32),
        floor_kelvin=floor_kelvin.astype(f32),
        floor_lit_p=floor_lit_p.astype(f32),
    )


def get_wall_columns(table: WindowTable, b: int, wall_length: float) -> tuple[int, float]:
    """Window columns on one wall of building ``b``, and where column 0's band starts.

    Columns are spaced by the building's pitch inside the side margins, with
    the leftover centered.

    Returns:
        tuple[int, float]: (column count, along-wall start of column 0's band).
    """
    side = float(table.side_margin[b])
    pitch = float(table.pitch[b])
    usable = wall_length - 2.0 * side
    if usable <= 0.0:
        return 0, side
    cols = int(np.floor(usable / pitch))
    return cols, side + (usable - cols * pitch) / 2.0


def get_window_draws(
    table: WindowTable, b: int, edge: int, rows: np.ndarray, cols: np.ndarray
) -> WindowDraws:
    """Per-window lit test, Kelvin and brightness for cells of one wall.

    Args:
        table (WindowTable): The window table.
        b (int): Building index in the table.
        edge (int): Footprint edge index of the wall.
        rows (np.ndarray): (N,) cell rows.
        cols (np.ndarray): (N,) cell columns.

    Returns:
        WindowDraws: One entry per cell.
    """
    seed = table.seed[b]
    rows_u = np.asarray(rows, dtype=np.uint32)
    cols_u = np.asarray(cols, dtype=np.uint32)
    floor = table.floor_start[b] + np.asarray(rows, dtype=np.int64)
    lit = rand01(seed, edge, rows_u, cols_u, SALT_WINDOW_LIT) < table.floor_lit_p[floor]
    u_kelvin = rand01(seed, edge, rows_u, cols_u, SALT_WINDOW_KELVIN)
    kelvin = table.floor_kelvin[floor] + table.jitter_k[b] * (np.float32(2.0) * u_kelvin - 1)
    u_bright = rand01(seed, edge, rows_u, cols_u, SALT_WINDOW_BRIGHTNESS)
    lo, hi = table.brightness_lo[b], table.brightness_hi[b]
    return WindowDraws(lit=lit, kelvin=kelvin, brightness=lo + u_bright * (hi - lo))


def _get_style_index(keys: BuildingKeys, styles: list[WindowStyle]) -> np.ndarray:
    """Each building's style: same base, highest ``min_height_m`` it reaches.

    Raises:
        ValueError: A building's zone class has no style starting at or below
            its height.
    """
    index = np.full(len(keys.seed), -1, dtype=np.int64)
    best = np.full(len(keys.seed), -np.inf)
    for i, style in enumerate(styles):
        fits = (
            (keys.zone_class == style.base)
            & (keys.height >= style.min_height_m)
            & (style.min_height_m > best)
        )
        index[fits] = i
        best[fits] = style.min_height_m
    if (index < 0).any():
        missing = sorted(set(keys.zone_class[index < 0]))
        raise ValueError(f"No window style fits buildings of zone class {missing}")
    return index


def _pick(
    seed: np.ndarray, style_index: np.ndarray, ranges: list[FloatRange], salt: int
) -> np.ndarray:
    """One per-building value from each building's style range."""
    lo = np.array([r.lo for r in ranges], dtype=np.float64)[style_index]
    hi = np.array([r.hi for r in ranges], dtype=np.float64)[style_index]
    u = rand01(seed, BUILDING_KEY, 0, 0, salt).astype(np.float64)
    return lo + u * (hi - lo)


def _get_rows(
    building_height: np.ndarray,
    floor_height: np.ndarray,
    window_height: np.ndarray,
    sill_margin: np.ndarray,
    roof_margin: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Window rows per building, and the height row 0's floor band starts at.

    Rows are spaced by the floor height between the margins, leftover
    centered. A building too short for a full floor still gets one row when a
    window fits, so one-story houses show lit windows.

    Returns:
        tuple[np.ndarray, np.ndarray]: (rows int32, row_base float64).
    """
    usable = building_height - roof_margin - sill_margin
    rows = np.where(usable > 0.0, np.floor(np.maximum(usable, 0.0) / floor_height), 0.0)
    rows = np.where((rows == 0.0) & (usable >= window_height), 1.0, rows)
    row_base = sill_margin + (usable - rows * floor_height) / 2.0
    return rows.astype(np.int32), row_base


def _get_color_slices(
    seed: np.ndarray, style_index: np.ndarray, styles: list[WindowStyle]
) -> tuple[np.ndarray, np.ndarray]:
    """Each building's slice of its style's color range.

    The slice is ``building_color_spread_k`` wide (at most the whole range)
    and sits at a random spot inside the range.

    Returns:
        tuple[np.ndarray, np.ndarray]: (slice lo, slice hi) in Kelvin.
    """
    range_lo = np.array([s.color_temp_k.lo for s in styles])[style_index]
    range_hi = np.array([s.color_temp_k.hi for s in styles])[style_index]
    spread = np.array([s.building_color_spread_k for s in styles])[style_index]
    half = np.minimum(spread, range_hi - range_lo) / 2.0
    u = rand01(seed, BUILDING_KEY, 0, 0, _SALT_COLOR_CENTER).astype(np.float64)
    center = range_lo + half + u * (range_hi - range_lo - 2.0 * half)
    return center - half, center + half


def _get_floors(
    seed: np.ndarray,
    rows: np.ndarray,
    floor_start: np.ndarray,
    grouping: np.ndarray,
    slice_lo: np.ndarray,
    slice_hi: np.ndarray,
    lit_fraction: np.ndarray,
    correlation: np.ndarray,
    styles: list[WindowStyle],
    style_index: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Each floor's Kelvin and window lit probability.

    Grouped buildings split their floors into runs of ``floor_run_floors``
    floors (drawn per run). A run takes one Kelvin from the building's slice
    and a lit probability ``lit * (1 - c) + c * [run is on]``, where a run is
    on with probability ``lit``, so the expected lit share stays ``lit``.
    Ungrouped buildings give every floor the slice center and ``lit``; their
    per-window jitter spans the slice instead.

    Returns:
        tuple[np.ndarray, np.ndarray]: (floor Kelvin, floor lit probability),
        each (F,).
    """
    floor_building = np.repeat(np.arange(len(rows)), rows)
    floor_in_building = np.arange(len(floor_building)) - floor_start[floor_building]
    if len(floor_building) == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty

    run_slot = _get_run_slots(
        seed, rows, floor_start, floor_building, floor_in_building, styles, style_index
    )
    # Slot j holds run number floor_in_building[j] of building floor_building[j].
    slot_seed = seed[floor_building]
    slot_run = floor_in_building.astype(np.uint32)
    u_color = rand01(slot_seed, RUN_KEY, slot_run, 0, _SALT_RUN_COLOR).astype(np.float64)
    lo, hi = slice_lo[floor_building], slice_hi[floor_building]
    run_kelvin = lo + u_color * (hi - lo)
    lit = lit_fraction[floor_building]
    c = correlation[floor_building]
    run_on = rand01(slot_seed, RUN_KEY, slot_run, 0, _SALT_RUN_LIT) < lit
    run_lit_p = lit * (1.0 - c) + c * run_on

    grouped = grouping[floor_building]
    center = (lo + hi) / 2.0
    floor_kelvin = np.where(grouped, run_kelvin[run_slot], center)
    floor_lit_p = np.where(grouped, run_lit_p[run_slot], lit)
    return floor_kelvin, floor_lit_p


def _get_run_slots(
    seed: np.ndarray,
    rows: np.ndarray,
    floor_start: np.ndarray,
    floor_building: np.ndarray,
    floor_in_building: np.ndarray,
    styles: list[WindowStyle],
    style_index: np.ndarray,
) -> np.ndarray:
    """For every floor, the per-floor-array slot holding its run's values.

    Each building gets ``rows`` run slots (every run is at least one floor,
    so that is enough). Slot k's run length is drawn from the style's
    ``floor_run_floors``; a floor belongs to the run whose cumulative end
    first passes it. Vectorized over all buildings with one searchsorted over
    (building, run end) keys.

    Returns:
        np.ndarray: (F,) int64 slot index of each floor's run.
    """
    run_lo = np.array([s.floor_run_floors.lo for s in styles])[style_index]
    run_hi = np.array([s.floor_run_floors.hi for s in styles])[style_index]
    u_len = rand01(
        seed[floor_building], RUN_KEY, floor_in_building.astype(np.uint32), 0,
        _SALT_RUN_LENGTH,
    ).astype(np.float64)
    lo, hi = run_lo[floor_building], run_hi[floor_building]
    run_len = np.maximum(1, np.round(lo + u_len * (hi - lo))).astype(np.int64)

    total = np.cumsum(run_len)
    before_building = (total - run_len)[floor_start[floor_building]]
    run_end = total - before_building  # cumulative end within the building
    stride = int(run_end.max()) + 1
    keys = floor_building.astype(np.int64) * stride + run_end
    queries = floor_building.astype(np.int64) * stride + floor_in_building
    return np.searchsorted(keys, queries, side="right")


def _get_mean_kelvin(
    rows: np.ndarray, floor_kelvin: np.ndarray, slice_center: np.ndarray
) -> np.ndarray:
    """Mean floor Kelvin per building (the slice center when it has no floors)."""
    floor_building = np.repeat(np.arange(len(rows)), rows)
    sums = np.bincount(floor_building, weights=floor_kelvin, minlength=len(rows))
    return np.where(rows > 0, sums / np.maximum(rows, 1), slice_center)
