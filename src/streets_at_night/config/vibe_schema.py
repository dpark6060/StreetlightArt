"""What a vibe can be tuned with: its day and night skies, color filters and haze.

Every vibe has the same settings (VibeConfig) with its own values, which
``config.vibes`` defines. Colors have no default, so a vibe states its whole
palette; neon windows are the exception, as every city's signs can share one.
``gpu.vibe_uniforms`` sends the settings to shaders/city_neon.wgsl. Colors are
sRGB hex. They only matter while the vibe is on in Studio's View > Vibe.

A vibe holds only what it replaces: its colors, sky, haze, light filter, windows
and picture adjustments. How strong an effect is that every look has (outlines,
side shading, horizon glow, vignette, exposure) stays in the scene's own settings,
so one slider works everywhere.
"""

import math
from dataclasses import dataclass, field

from .ui_meta import color_field, slider_field, ui


@dataclass(kw_only=True)
class SkyDiscConfig:
    """What the sun and the moon have in common."""

    opacity: float = slider_field(1.0, "Opacity", "0 hides it and its glow.", 0.0, 1.0)
    side_deg: float = slider_field(
        0.0, "Left / right", "Slides it along the horizon. 0 is where the config "
        "camera faces.", -180.0, 180.0, "deg", "%.1f")
    height_deg: float = slider_field(
        10.0, "Down / up", "Height of its center above the horizon.", -20.0, 60.0,
        "deg", "%.1f")
    radius_deg: float = slider_field(
        5.0, "Size", "Radius in the sky. The real sun and moon are 0.25.", 1.0, 40.0,
        "deg", "%.1f")
    glow: float = slider_field(0.75, "Glow", "Strength of the glow around it.", 0.0, 1.0)
    glow_color: str = color_field("Glow color", "Color of the glow around it.")

    @property
    def face_colors(self) -> tuple[str, str, str]:
        """Colors of the disc at its top, middle and bottom."""
        raise NotImplementedError

    @property
    def lit_share(self) -> float:
        """How much of the disc is lit, 0 to 1."""
        return 1.0


@dataclass(kw_only=True)
class SunConfig(SkyDiscConfig):
    """The sun of a vibe's day."""

    top_color: str = color_field("Top", "Color at its top edge.")
    middle_color: str = color_field("Middle", "Color across its middle.")
    bottom_color: str = color_field("Bottom", "Color at its bottom edge.")

    @property
    def face_colors(self) -> tuple[str, str, str]:
        """Colors of the disc at its top, middle and bottom."""
        return self.top_color, self.middle_color, self.bottom_color


@dataclass(kw_only=True)
class MoonConfig(SkyDiscConfig):
    """The moon of a vibe's night."""

    phase: float = slider_field(
        0.5, "Phase", "0 is new, then it waxes to full at 0.5 and wanes to new at 1. "
        "The glow follows it.", 0.0, 1.0)
    surface: float = slider_field(
        0.25, "Surface", "How dark its seas are. 0 is a plain disc.", 0.0, 1.0)
    tint: str = color_field("Tint", "Color of its lit side.")

    @property
    def face_colors(self) -> tuple[str, str, str]:
        """Colors of the disc at its top, middle and bottom."""
        return self.tint, self.tint, self.tint

    @property
    def lit_share(self) -> float:
        """How much of the disc is lit, 0 to 1."""
        return 0.5 - 0.5 * math.cos(math.tau * self.phase)


@dataclass(kw_only=True)
class SkyConfig:
    """The sky's gradient and stars."""

    horizon: str = color_field("Horizon", "Color at the horizon.")
    middle: str = color_field("Middle", "Color halfway up the gradient.")
    top: str = color_field("Top", "Color from the gradient's end up.")
    height_deg: float = slider_field(
        24.0, "Gradient height", "How far up the sky the gradient ends.", 3.0, 90.0, "deg", "%.0f")
    stars: float = slider_field(6.0, "Stars", "Brightness of the stars, while Scene > Grade and sky > Stars is "
        "on.", 0.0, 20.0, fmt="%.1f")


@dataclass(kw_only=True)
class HazeConfig:
    """The haze over distant ground."""

    amount: float = slider_field(0.75, "Amount", "The most the haze covers.", 0.0, 1.0)
    distance_km: float = slider_field(
        4.0, "Distance", "How far away it has built up to about two thirds. Lower it for a low "
        "camera among buildings.", 0.2, 60.0,
        "km", "%.1f")
    disc_share: float = slider_field(
        0.4, "Sun/moon in haze", "How much the haze and the sun or moon affect each other: "
        "haze hides the disc near the horizon, and glows in its color around it. Haze "
        "amount scales it too.", 0.0, 1.0)
    near_color: str = color_field("Near", "Its color over the city.")
    far_color: str = color_field("Far", "Its color where it is thickest, and where it meets the sky.")


@dataclass(kw_only=True)
class DayConfig:
    """The sky and haze of a vibe while it is day."""

    sun: SunConfig = field(metadata=ui("Sun", "Where the sun stands, its size and colors."))
    sky: SkyConfig = field(metadata=ui("Day sky", "The sky's gradient and stars."))
    haze: HazeConfig = field(metadata=ui("Day haze", "Haze over distant ground."))

    @property
    def disc(self) -> SkyDiscConfig:
        """What stands in the sky."""
        return self.sun


@dataclass(kw_only=True)
class NightConfig:
    """The sky and haze of a vibe while it is night."""

    moon: MoonConfig = field(metadata=ui("Moon", "Where the moon stands, its phase, size and tint."))
    sky: SkyConfig = field(metadata=ui("Night sky", "The sky's gradient and stars."))
    haze: HazeConfig = field(metadata=ui("Night haze", "Haze over distant ground."))

    @property
    def disc(self) -> SkyDiscConfig:
        """What stands in the sky."""
        return self.moon


@dataclass(kw_only=True)
class LightFilterConfig:
    """The filter that recolors the city's light by brightness and warmth."""

    strength: float = slider_field(
        1.0, "Filter strength", "Mixes the city's own colors (0) with the filter's (1).", 0.0, 1.0)
    gain: float = slider_field(
        1.0, "Brightness into the filter", "Above 1 pushes lights toward the hot end of the "
        "ramps, below 1 toward the shadows.", 0.2, 3.0)
    split: float = slider_field(
        0.26, "Warm / cool split", "Lights warmer than this take the warm colors, the rest "
        "the cool ones. Lower turns more of the city warm.", -0.5, 1.0)
    shadow: str = color_field("Shadows", "Ground and everything unlit.")
    warm_dim: str = color_field("Warm, dim", "Edges of sodium light pools.")
    warm_mid: str = color_field("Warm, medium", "Middle of sodium light pools.")
    warm_bright: str = color_field("Warm, bright", "Brightest pools and glows.")
    warm_hot: str = color_field("Warm, hottest", "Lamp cores.")
    cool_dim: str = color_field("Cool, dim", "Edges of white and blue light pools.")
    cool_mid: str = color_field("Cool, medium", "Middle of white and blue pools.")
    cool_bright: str = color_field("Cool, bright", "Brightest pools and glows.")
    cool_hot: str = color_field("Cool, hottest", "Lamp cores.")
    walls: str = color_field("Unlit walls", "Building walls no light reaches.")
    roofs: str = color_field("Unlit roofs", "Roofs no light reaches.")
    outline: str = color_field(
        "Building outlines", "Their strength and width are in Buildings > Outlines and shading.")


@dataclass(kw_only=True)
class NeonWindowsConfig:
    """Lit windows in sign colors, a few neighbors at a time."""

    share: float = slider_field(
        0.0, "Share", "Part of the lit windows that take one of the colors below.", 0.0, 1.0)
    glow: float = slider_field(1.2, "Brightness", "How bright those windows are.", 0.2, 3.0)
    first: str = color_field("Color 1", "One of the colors, picked at random.", "#FF2E1F")
    second: str = color_field("Color 2", "One of the colors, picked at random.", "#FF7A18")
    third: str = color_field("Color 3", "One of the colors, picked at random.", "#FF1E9C")
    fourth: str = color_field("Color 4", "One of the colors, picked at random.", "#22E6FF")


@dataclass(kw_only=True)
class ImageConfig:
    """Adjustments to the finished picture."""

    hue_deg: float = slider_field(
        0.0, "Hue shift", "Turns every color around the color wheel.", -180.0, 180.0, "deg", "%.0f")
    saturation: float = slider_field(1.0, "Saturation", "0 is black and white.", 0.0, 2.0)
    contrast: float = slider_field(1.0, "Contrast", "Spreads tones away from middle gray.", 0.5, 2.0)
    brightness: float = slider_field(1.0, "Brightness", "Multiplies the whole picture.", 0.2, 2.0)


@dataclass(kw_only=True)
class VibeConfig:
    """Everything a vibe can be tuned with. ``is_night`` picks the sky that is drawn."""

    is_night: bool = field(default=False, metadata=ui(
        "Night", "Night has the moon, day has the sun. Each has its own sky and haze."))
    day: DayConfig = field(metadata=ui("Day", "Sun, sky and haze while Night is off."))
    night: NightConfig = field(metadata=ui("Night", "Moon, sky and haze while Night is on."))
    lights: LightFilterConfig = field(metadata=ui(
        "Light filter", "The colors the city's lights turn into, day and night."))
    windows: NeonWindowsConfig = field(default_factory=NeonWindowsConfig, metadata=ui(
        "Neon windows", "Lit windows in the colors of signs."))
    image: ImageConfig = field(default_factory=ImageConfig, metadata=ui(
        "Whole picture", "Hue, saturation, contrast and brightness."))

    @property
    def time_of_day(self) -> DayConfig | NightConfig:
        """The sky and haze that are drawn."""
        return self.night if self.is_night else self.day
