"""The weather at a place: wind, rain, snow, clouds and lightning.

``[weather]`` in the place file, all off by default. GPU city renderer only
(``gpu.weather_renderer``). What is on shows in every look and in exports; how
far it has moved is the live view's (``scene.weather_motion``).
"""

from dataclasses import dataclass, field

from .ui_meta import MOTION, color_field, slider_field, ui

_DIRECTION_TOOLTIP: str = (
    "Which way it goes, as you see it: 0 is straight down, -180 all the way to the left, 180 all "
    "the way to the right. It stays so when you turn the view.")


@dataclass(kw_only=True)
class WindConfig:
    """The wind that pushes the clouds. Rain and snow have directions of their own."""

    speed: float = slider_field(
        4.0, "Speed", "How fast the clouds drift.", 0.0, 25.0, "m/s", "%.1f", MOTION)
    from_deg: float = slider_field(
        250.0, "From", "Compass direction it blows from: 0 is north, 90 east. Turns the ripples on "
        "water too.", 0.0, 360.0, "deg", "%.0f")
    gusts: float = slider_field(
        0.3, "Gusts", "How much its speed rises and falls, and how much the lean of rain and snow "
        "does. 0 is steady.", 0.0, 1.0)


@dataclass(kw_only=True)
class PrecipitationConfig:
    """What rain and snow have in common."""

    enabled: bool = field(default=False, metadata=ui("On", "Let it fall."))
    amount: float = slider_field(0.5, "Amount", "How many are in the air.", 0.0, 1.0)
    speed: float
    direction: float
    size_mm: float
    brightness: float = slider_field(
        1.0, "Brightness", "How bright they are, lit or not.", 0.0, 4.0)
    light_catch: float = slider_field(
        0.7, "City light", "How much of the light behind them they pick up. 0 leaves them an "
        "even gray.", 0.0, 1.0)
    color: str
    visibility_km: float


@dataclass(kw_only=True)
class RainConfig(PrecipitationConfig):
    """Rain: fast streaks, and wet ground."""

    speed: float = slider_field(
        7.0, "Speed", "Drizzle falls at 3 m/s, big drops at 9; a storm drives it faster. Faster "
        "makes longer streaks.", 0.0, 40.0, "m/s", "%.1f")
    direction: float = slider_field(
        0.0, "Direction", _DIRECTION_TOOLTIP, -180.0, 180.0, fmt="%.0f")
    size_mm: float = slider_field(3.0, "Drop width", "Real drops are 1 to 5.", 0.5, 12.0, "mm", "%.1f")
    streak_ms: float = slider_field(
        33.0, "Streak", "How long each drop smears, as a camera's shutter time. Longer makes "
        "longer streaks.", 2.0, 125.0, "ms", "%.0f")
    color: str = color_field("Color", "Color of the rain and of the haze it makes.", "#A9B8CC")
    visibility_km: float = slider_field(
        30.0, "Visibility", "How far away the city fades into the rain.", 0.5, 60.0, "km", "%.1f")
    wetness: float = slider_field(
        0.7, "Wet ground", "Darkens the ground and lets it mirror lamps and windows.", 0.0, 1.0)


@dataclass(kw_only=True)
class SnowConfig(PrecipitationConfig):
    """Snow: slow flakes that drift about, and white ground."""

    speed: float = slider_field(
        1.1, "Speed", "Real flakes fall at 0.5 to 2 m/s; a blizzard drives them at 15.", 0.0, 20.0,
        "m/s", "%.1f", MOTION)
    direction: float = slider_field(
        0.0, "Direction", _DIRECTION_TOOLTIP, -180.0, 180.0, fmt="%.0f", work=MOTION)
    size_mm: float = slider_field(20.0, "Flake size", "Real flakes are 2 to 40.", 2.0, 60.0, "mm", "%.0f")
    flutter_m: float = slider_field(
        0.15, "Flutter", "How far flakes swing from side to side.", 0.0, 1.0, "m")
    color: str = color_field("Color", "Color of the flakes and of the haze they make.", "#C8D2E6")
    visibility_km: float = slider_field(
        18.0, "Visibility", "How far away the city fades into the snow.", 0.3, 60.0, "km", "%.1f")
    cover: float = slider_field(
        0.7, "On the ground", "How much of the ground and roofs is white.", 0.0, 1.0)


@dataclass(kw_only=True)
class CloudConfig:
    """One layer of cloud over the city, lit by it from below."""

    enabled: bool = field(default=False, metadata=ui("On", "Draw the clouds."))
    base_m: float = slider_field(
        1200.0, "Height", "Height of their underside above the city. Fly through them, or look "
        "down on them from above.", 50.0, 6000.0, "m", "%.0f")
    thickness_m: float = slider_field(
        500.0, "Thickness", "Height of the tallest clouds, from underside to top.", 50.0, 2500.0,
        "m", "%.0f")
    coverage: float = slider_field(
        0.6, "Coverage", "Share of the sky they fill.", 0.0, 1.0)
    darkness: float = slider_field(
        0.2, "Darkness", "How little light they give back. 1 is black.", 0.0, 1.0)
    color: str = color_field("Color", "Tints all the light they give back.", "#D8DCE6")
    density: float = slider_field(
        0.5, "Density", "How fast things vanish in them. Low is mist you can see the city "
        "through.", 0.0, 1.0)
    softness: float = slider_field(
        0.5, "Soft edges", "0 gives clear gaps between clouds, 1 lets them thin out slowly.", 0.0, 1.0)
    feature_km: float = slider_field(
        3.0, "Size", "Width of a typical cloud.", 0.5, 15.0, "km", "%.1f")
    detail: float = slider_field(0.5, "Detail", "Smaller lumps on the big ones.", 0.0, 1.0)
    city_glow: float = slider_field(
        1.0, "City glow", "Light from the city on their underside. Lower clouds catch more, in "
        "smaller patches.", 0.0, 4.0)
    moonlight: float = slider_field(1.0, "Moonlight", "Light on their tops.", 0.0, 4.0)
    moonlight_color: str = color_field("Moonlight color", "Color of the light on their tops.", "#9DB2DC")
    fade_km: float = slider_field(
        35.0, "Farthest", "They thin out toward this distance.", 5.0, 60.0, "km", "%.0f")
    speed_up: float = slider_field(
        8.0, "Time lapse", "They drift with the wind, this many times faster than it.", 0.0, 100.0,
        "x", "%.0f", MOTION)


@dataclass(kw_only=True)
class LightningConfig:
    """Lightning around the city, and its thunder."""

    enabled: bool = field(default=False, metadata=ui("On", "Let lightning strike."))
    per_minute: float = slider_field(
        6.0, "Frequency", "Flashes a minute, on average. There is always a second of dark between "
        "two.", 0.5, 30.0, "/min", "%.1f", MOTION)
    bolt_share: float = slider_field(
        0.4, "Bolts", "Share that reach the ground. The rest only light up the clouds.", 0.0, 1.0)
    radius_km: float = slider_field(
        8.0, "Storm size", "How far from the city's middle it strikes.", 0.5, 30.0, "km", "%.1f")
    cloud_light: float = slider_field(1.0, "Light in the clouds", "How bright a flash is inside them.", 0.0, 4.0)
    city_light: float = slider_field(1.0, "Light on the city", "How much it lights streets and buildings.", 0.0, 4.0)
    color: str = color_field("Color", "Color of the bolt and its light.", "#C4D4FF")
    is_smooth: bool = field(default=False, metadata=ui(
        "No flicker", "Each flash swells and fades once, softly. Easier on the eyes.", work=MOTION))
    thunder: float = slider_field(
        0.7, "Thunder", "Its volume. It arrives late: 3 seconds for every kilometer.", 0.0, 1.0,
        work=MOTION)
    still_strike: int = field(default=0, metadata=ui(
        "Strike in exports", "Which flash a still picture shows: each number is another one, 0 is "
        "none. View > Moving weather off shows it here too.", 0, 50))


@dataclass(kw_only=True)
class WeatherConfig:
    """All the weather at a place."""

    is_over_look: bool = field(default=False, metadata=ui(
        "Keep its own colors", "Off, the weather lies under a vibe, which recolors it. On, it "
        "lies over the vibe in its own colors."))
    wind: WindConfig = field(default_factory=WindConfig, metadata=ui("Wind", "What moves the clouds."))
    rain: RainConfig = field(default_factory=RainConfig, metadata=ui("Rain", "Streaks and wet ground."))
    snow: SnowConfig = field(default_factory=SnowConfig, metadata=ui("Snow", "Flakes and white ground."))
    clouds: CloudConfig = field(default_factory=CloudConfig, metadata=ui("Clouds", "A layer over the city."))
    lightning: LightningConfig = field(
        default_factory=LightningConfig, metadata=ui("Lightning", "Flashes, bolts and thunder."))

    @property
    def is_on(self) -> bool:
        """True while any of it is drawn."""
        return any(
            part.enabled for part in (self.rain, self.snow, self.clouds, self.lightning))
