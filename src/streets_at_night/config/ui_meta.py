"""How an editor shows a config field: label, tooltip, range, unit, and edit cost.

Schema fields carry a ``UiMeta`` under the ``"ui"`` metadata key (see ``ui``).
Editors read it by reflection; the field's type picks the control unless
``control`` overrides it. Plain data with no UI imports, so ``schema.py`` can
use it.

Every field names the work an edit has to redo:
  RENDER    - nothing but the next frame (uniforms)
  LIGHTS    - re-evaluate the light table (~40 ms)
  WINDOWS   - re-evaluate the window table
  PLACEMENT - re-place lights in the background (~3 s)
  GEOMETRY  - rebuild static GPU geometry in the background (~4 s)
"""

from dataclasses import dataclass

RENDER, LIGHTS, WINDOWS, PLACEMENT, GEOMETRY = (
    "render", "lights", "windows", "placement", "geometry",
)
WORK_ORDER: tuple[str, ...] = (RENDER, LIGHTS, WINDOWS, PLACEMENT, GEOMETRY)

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
) -> dict:
    """Field metadata carrying a UiMeta, for ``dataclasses.field(metadata=...)``.

    Raises:
        ValueError: ``work`` is not one of WORK_ORDER.
    """
    if work not in WORK_ORDER:
        raise ValueError(f"Unknown work tag {work!r}; expected one of {WORK_ORDER}")
    return {"ui": UiMeta(label, tooltip, lo, hi, work, unit, fmt, control, options)}
