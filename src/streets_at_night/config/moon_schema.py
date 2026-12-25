"""The moon of the normal night look.

``[moon]`` in the look, off by default. GPU city renderer only (``gpu.night_sky``).
A vibe has a moon of its own (``vibe_schema.MoonConfig``).
"""

from dataclasses import dataclass, field

from .ui_meta import color_field, slider_field, ui
from .vibe_schema import MoonConfig

_VIBE_NOTE: str = "The vibe has its own: View > Vibe > Night > moon."


@dataclass(kw_only=True)
class NightMoonConfig(MoonConfig):
    """A moon that adds its light to the sky."""

    enabled: bool = field(default=False, metadata=ui(
        "On", "Draw the moon. Hills, buildings and clouds hide it, and water mirrors it.",
        vibe_note=_VIBE_NOTE))
    opacity: float = slider_field(
        1.0, "Brightness", "Of its lit side and its glow. A camera exposed for city lights shows "
        "the real moon as pure white.", 0.0, 4.0, vibe_note=_VIBE_NOTE)
    side_deg: float = slider_field(
        0.0, "Left / right", "Slides it along the horizon. 0 is where the config camera faces.",
        -180.0, 180.0, "deg", "%.1f", vibe_note=_VIBE_NOTE)
    height_deg: float = slider_field(
        10.0, "Down / up", "Height of its center above the horizon.", -20.0, 90.0, "deg", "%.1f",
        vibe_note=_VIBE_NOTE)
    radius_deg: float = slider_field(
        1.0, "Size", "Radius in the sky. The real moon is 0.25.", 0.25, 20.0, "deg", "%.2f",
        vibe_note=_VIBE_NOTE)
    glow: float = slider_field(
        0.2, "Glow", "Strength of the glow around it.", 0.0, 1.0, vibe_note=_VIBE_NOTE)
    glow_color: str = color_field(
        "Glow color", "Color of the glow around it.", "#8FA6D8", vibe_note=_VIBE_NOTE)
    phase: float = slider_field(
        0.4, "Phase", "0 is new, then it waxes to full at 0.5 and wanes to new at 1. "
        "The glow follows it.", 0.0, 1.0, vibe_note=_VIBE_NOTE)
    surface: float = slider_field(
        0.6, "Surface", "How dark its seas are. 0 is a plain disc.", 0.0, 1.0, vibe_note=_VIBE_NOTE)
    tint: str = color_field("Tint", "Color of its lit side.", "#FFF6E4", vibe_note=_VIBE_NOTE)
