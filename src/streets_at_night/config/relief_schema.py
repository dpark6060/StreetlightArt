"""What sets overlapping buildings apart: a faint outline and side shading.

``[relief]`` holds them for the normal look and every vibe alike; a vibe only has
its own outline color. GPU city renderer only (``relief`` in
gpu/shaders/city_common.wgsl).
"""

from dataclasses import dataclass, field

from .ui_meta import ui


@dataclass
class ReliefConfig:
    """How buildings are set apart from what is behind them and from their own sides."""

    outline: float = field(default=0.35, metadata=ui(
        "Outline", "A faint line where a building stands in front of something farther away, "
        "and a fainter one along its corners and roof edges. It fades out in the distance. "
        "0 turns it off.", 0.0, 1.0, fmt="%.2f"))
    outline_width_px: float = field(default=1.0, metadata=ui(
        "Outline width", "In pixels of a picture 1080 pixels high. Larger pictures get a wider "
        "line, so exports match.", 1.0, 6.0, unit="px", fmt="%.1f"))
    side_shading: float = field(default=0.4, metadata=ui(
        "Side shading", "How much lighter walls facing the light are than those turned away. The "
        "light is a vibe's sun or moon; without a vibe it comes from the northeast. 0 turns it "
        "off.", 0.0, 1.0, fmt="%.2f"))
    color: str = field(default="#8C96AA", metadata=ui(
        "Color", "Color of the outline and of the light on the walls.", control="color",
        vibe_note="The vibe has its own: View > Vibe > Light filter > Building outlines."))
