"""How an editor shows a config field: label, tooltip, range, unit, and edit cost.

Schema fields carry a ``UiMeta`` under the ``"ui"`` metadata key (see ``ui``).
Editors read it by reflection; the field's type picks the control unless
``control`` overrides it. Plain data with no UI imports, so ``schema.py`` can
use it.

Every field names the work an edit has to redo:
  MOTION    - nothing: it changes only movement or sound in the live view
  RENDER    - nothing but the next frame (uniforms)
  LIGHTS    - re-evaluate the light table (~40 ms)
  WINDOWS   - re-evaluate the window table
  PLACEMENT - re-place lights in the background (~3 s)
  GEOMETRY  - rebuild static GPU geometry in the background (~4 s)
"""

import typing as t
from dataclasses import MISSING, dataclass, field

MOTION, RENDER, LIGHTS, WINDOWS, PLACEMENT, GEOMETRY = (
    "motion", "render", "lights", "windows", "placement", "geometry",
)
WORK_ORDER: tuple[str, ...] = (MOTION, RENDER, LIGHTS, WINDOWS, PLACEMENT, GEOMETRY)

# Control override that keeps a field out of the inspector, for containers
# that get their own panels (e.g. one panel per window style).
HIDDEN = "hidden"


@dataclass(frozen=True)
class UiMeta:
    """Presentation of one config field.

    Attributes:
        label: Short label.
        tooltip: What the value does to the picture.
        lo: Slider minimum.
        hi: Slider maximum.
        work: What an edit redoes (one of WORK_ORDER).
        unit: Unit suffix for the label.
        fmt: printf format for the value.
        control: Control override; empty means chosen from the field's type.
        options: Choices for a combo.
        vibe_note: Set when the field does nothing while a vibe is on, because
            the vibe has its own: says where that is. Studio grays the row out,
            and tests/test_look_settings.py checks that it is true.
    """

    label: str
    tooltip: str
    lo: float
    hi: float
    work: str
    unit: str
    fmt: str
    control: str
    options: tuple[str, ...]
    vibe_note: str = ""


def ui(
    label: str,
    tooltip: str,
    lo: float = 0.0,
    hi: float = 1.0,
    *,
    work: str = RENDER,
    unit: str = "",
    fmt: str = "%.2f",
    control: str = "",
    options: tuple[str, ...] = (),
    vibe_note: str = "",
) -> dict:
    """Field metadata carrying a UiMeta, for ``dataclasses.field(metadata=...)``.

    Raises:
        ValueError: ``work`` is not one of WORK_ORDER.
    """
    if work not in WORK_ORDER:
        raise ValueError(f"Unknown work tag {work!r}; expected one of {WORK_ORDER}")
    return {
        "ui": UiMeta(label, tooltip, lo, hi, work, unit, fmt, control, options, vibe_note)
    }


def color_field(
    label: str, tooltip: str, default: str = MISSING, vibe_note: str = ""
) -> t.Any:
    """A dataclass field holding an sRGB hex color, with a picker."""
    return field(
        default=default, metadata=ui(label, tooltip, control="color", vibe_note=vibe_note))


def slider_field(  # noqa: PLR0913 - one slider's range and text
    default: float, label: str, tooltip: str, lo: float, hi: float, unit: str = "",
    fmt: str = "%.2f", work: str = RENDER, vibe_note: str = "",
) -> t.Any:
    """A dataclass field holding a number, with a slider."""
    return field(default=default, metadata=ui(
        label, tooltip, lo, hi, unit=unit, fmt=fmt, work=work, vibe_note=vibe_note))
