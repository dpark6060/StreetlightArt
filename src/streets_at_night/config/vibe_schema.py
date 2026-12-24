"""Settings of Studio's vibes: a vibe's sun, color filters, sky and haze.

Every vibe has the same settings (NeonConfig) with its own values: the class
defaults are Vaporwave, ``build_cyberpunk`` gives Cyberpunk. ``gpu.vibes.pack_neon``
sends them to shaders/city_neon.wgsl. Colors are sRGB hex. They only matter
while the vibe is on in Studio's View > Vibe.
"""

from dataclasses import dataclass, field

from .ui_meta import ui


def _color(default: str, label: str, tooltip: str) -> str:
    """A color field with a picker."""
    return field(default=default, metadata=ui(label, tooltip, control="color"))


def _slider(  # noqa: PLR0913 - one slider's range and text
    default: float, label: str, tooltip: str, lo: float, hi: float, unit: str = "", fmt: str = "%.2f"
) -> float:
    """A number field with a slider."""
    return field(default=default, metadata=ui(label, tooltip, lo, hi, unit=unit, fmt=fmt))


@dataclass
class NeonSunConfig:
    """The sun on the horizon."""

    opacity: float = _slider(1.0, "Opacity", "0 hides the sun and its glow.", 0.0, 1.0)
    side_deg: float = _slider(
        0.0, "Left / right", "Slides the sun along the horizon. 0 is where the config "
        "camera faces.", -180.0, 180.0, "deg", "%.1f")
    height_deg: float = _slider(
        2.6, "Down / up", "Height of the sun's center above the horizon.", -20.0, 60.0,
        "deg", "%.1f")
    radius_deg: float = _slider(
        10.5, "Size", "Radius of the sun in the sky. The real one is 0.25.", 1.0, 40.0,
        "deg", "%.1f")
    glow: float = _slider(0.75, "Glow", "Strength of the glow around it.", 0.0, 1.0)
    glow_color: str = _color("#FF2896", "Glow color", "Color of the glow around it.")
    top_color: str = _color("#FF1E7E", "Top", "Color at its top edge.")
    middle_color: str = _color("#FFA668", "Middle", "Color across its middle.")
    bottom_color: str = _color("#FFDE8A", "Bottom", "Color at its bottom edge.")


@dataclass
class NeonLightsConfig:
    """The filter that recolors the city's light by brightness and warmth."""

    strength: float = _slider(
        1.0, "Filter strength", "Mixes the city's own colors (0) with the filter's (1).", 0.0, 1.0)
    gain: float = _slider(
        1.0, "Brightness into the filter", "Above 1 pushes lights toward the hot end of the "
        "ramps, below 1 toward the shadows.", 0.2, 3.0)
    split: float = _slider(
        0.26, "Warm / cool split", "Lights warmer than this take the warm colors, the rest "
        "the cool ones. Lower turns more of the city warm.", -0.5, 1.0)
    shadow: str = _color("#0C0726", "Shadows", "Ground and everything unlit.")
    warm_dim: str = _color("#781080", "Warm, dim", "Edges of sodium light pools.")
    warm_mid: str = _color("#F02092", "Warm, medium", "Middle of sodium light pools.")
    warm_bright: str = _color("#FF7678", "Warm, bright", "Brightest pools and glows.")
    warm_hot: str = _color("#FFE2B2", "Warm, hottest", "Lamp cores.")
    cool_dim: str = _color("#2C2896", "Cool, dim", "Edges of white and blue light pools.")
    cool_mid: str = _color("#2A7CE2", "Cool, medium", "Middle of white and blue pools.")
    cool_bright: str = _color("#48D6F5", "Cool, bright", "Brightest pools and glows.")
    cool_hot: str = _color("#E2FAFF", "Cool, hottest", "Lamp cores.")
    walls: str = _color("#301A68", "Unlit walls", "Building walls no light reaches.")
    roofs: str = _color("#1C1046", "Unlit roofs", "Roofs no light reaches.")


@dataclass
class NeonWindowsConfig:
    """Lit windows in sign colors, a few neighbors at a time."""

    share: float = _slider(
        0.0, "Share", "Part of the lit windows that take one of the colors below.", 0.0, 1.0)
    glow: float = _slider(1.2, "Brightness", "How bright those windows are.", 0.2, 3.0)
    first: str = _color("#FF2E1F", "Color 1", "One of the colors, picked at random.")
    second: str = _color("#FF7A18", "Color 2", "One of the colors, picked at random.")
    third: str = _color("#FF1E9C", "Color 3", "One of the colors, picked at random.")
    fourth: str = _color("#22E6FF", "Color 4", "One of the colors, picked at random.")


@dataclass
class NeonSkyConfig:
    """The sky's gradient and stars."""

    horizon: str = _color("#CE1E96", "Horizon", "Color at the horizon.")
    middle: str = _color("#560C9E", "Middle", "Color halfway up the gradient.")
    top: str = _color("#1C0480", "Top", "Color from the gradient's end up.")
    height_deg: float = _slider(
        24.0, "Gradient height", "How far up the sky the gradient ends.", 3.0, 90.0, "deg", "%.0f")
    stars: float = _slider(6.0, "Stars", "Brightness of the stars.", 0.0, 20.0, fmt="%.1f")


@dataclass
class NeonHazeConfig:
    """The haze over distant ground."""

    amount: float = _slider(0.75, "Amount", "The most the haze covers.", 0.0, 1.0)
    distance_km: float = _slider(
        14.0, "Distance", "How far away it has built up to about two thirds.", 1.0, 60.0,
        "km", "%.1f")
    near_color: str = _color("#681C98", "Near", "Its color over the city.")
    far_color: str = _color("#BE229E", "Far", "Its color from 60 km out, where it meets the sky.")


@dataclass
class NeonImageConfig:
    """Adjustments to the finished picture."""

    hue_deg: float = _slider(
        0.0, "Hue shift", "Turns every color around the color wheel.", -180.0, 180.0, "deg", "%.0f")
    saturation: float = _slider(1.0, "Saturation", "0 is black and white.", 0.0, 2.0)
    contrast: float = _slider(1.0, "Contrast", "Spreads tones away from middle gray.", 0.5, 2.0)
    brightness: float = _slider(1.0, "Brightness", "Multiplies the whole picture.", 0.2, 2.0)


@dataclass
class NeonConfig:
    """Everything a vibe can be tuned with."""

    sun: NeonSunConfig = field(default_factory=NeonSunConfig, metadata=ui(
        "Sun", "Where the sun stands, its size and colors."))
    lights: NeonLightsConfig = field(default_factory=NeonLightsConfig, metadata=ui(
        "Light filter", "The colors the city's lights turn into."))
    windows: NeonWindowsConfig = field(default_factory=NeonWindowsConfig, metadata=ui(
        "Neon windows", "Lit windows in the colors of signs."))
    sky: NeonSkyConfig = field(default_factory=NeonSkyConfig, metadata=ui(
        "Sky", "The sky's gradient and stars."))
    haze: NeonHazeConfig = field(default_factory=NeonHazeConfig, metadata=ui(
        "Haze", "Haze over distant ground."))
    image: NeonImageConfig = field(default_factory=NeonImageConfig, metadata=ui(
        "Whole picture", "Hue, saturation, contrast and brightness."))


def build_cyberpunk() -> NeonConfig:
    """The cyberpunk vibe: navy blocks, cyan streets, orange lamps, red windows, no sun."""
    return NeonConfig(
        sun=NeonSunConfig(opacity=0.0),
        lights=NeonLightsConfig(
            gain=1.15, split=0.5, shadow="#040A1A",
            warm_dim="#3A1410", warm_mid="#C8480E", warm_bright="#FF9226", warm_hot="#FFE6B0",
            cool_dim="#072C4C", cool_mid="#0A7FB4", cool_bright="#25DCF2", cool_hot="#DCFCFF",
            walls="#12264A", roofs="#0C1A36",
        ),
        windows=NeonWindowsConfig(share=0.5),
        sky=NeonSkyConfig(
            horizon="#0C3A60", middle="#081A3A", top="#040A1C", height_deg=26.0, stars=1.0),
        haze=NeonHazeConfig(
            amount=0.9, distance_km=16.0, near_color="#0A2A50", far_color="#0C3A60"),
        image=NeonImageConfig(contrast=1.05),
    )
