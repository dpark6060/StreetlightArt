"""Water that ripples and reflects.

``[water]`` in the look, off by default. GPU city renderer only
(``gpu.water_renderer``). Its color is ``zones.colors.water``, and the wind that
turns the ripples is ``weather.wind``.
"""

from dataclasses import dataclass, field

from .ui_meta import GEOMETRY, MOTION, slider_field, ui


@dataclass(kw_only=True)
class WaterConfig:
    """The sea, lakes and rivers."""

    enabled: bool = field(default=False, metadata=ui(
        "Reflections", "Let water ripple and reflect the sky, buildings and lamps. The first time, "
        "it downloads the water's outlines.", work=GEOMETRY))
    ripple_strength: float = slider_field(
        0.5, "Ripple strength", "How steep the ripples are. 0 is a mirror, 1 a light breeze, 3 a "
        "strong wind. Steeper ripples stretch reflections into longer streaks.", 0.0, 3.0)
    ripple_m: float = slider_field(
        1.5, "Ripple size", "Length of a typical ripple. Only shows close up, or when it is large. "
        "Cmd+click (Ctrl off macOS) to type a size.", 0.2, 200.0, "m", "%.1f")
    patches: float = slider_field(
        0.4, "Calm patches", "How much calmer and rougher spots differ, as gusts leave them.",
        0.0, 1.0)
    patch_speed: float = slider_field(
        3.0, "Patch speed", "How fast the calm and rough spots drift with the wind; 0 holds them. "
        "They are about 500 m apart. View > Moving water shows it.", 0.0, 30.0, "m/s", "%.1f",
        MOTION)
    reflection: float = slider_field(
        1.0, "Reflection", "How much water reflects. 1 is real: a little looking down on it, a lot "
        "across it.", 0.0, 5.0)
    buildings: float = slider_field(
        4.0, "Buildings", "Strength of lit buildings in the water. 1 is real, which looks dim next "
        "to photos: those are exposed for longer.", 0.0, 10.0)
    lamps: float = slider_field(
        4.0, "Lamps", "Strength of the streaks lamps make on the water; 1 is real. Cars make none.",
        0.0, 10.0)
    speed: float = slider_field(
        1.0, "Speed", "How fast ripples move. View > Moving water shows it.", 0.0, 3.0, "x",
        work=MOTION)
    loop_s: float = slider_field(
        20.0, "Loop", "The ripples repeat after this long, without a jump.", 4.0, 60.0, "s", "%.0f",
        MOTION)
