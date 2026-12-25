"""Every vibe there is: the looks under Studio's View > Vibe.

To add one, write a ``Vibe`` here and list it in ``VIBES``. Its menu item, panel,
song and ``[vibes.<name>]`` settings all come from that.
"""

import copy
from dataclasses import dataclass
from pathlib import Path

from .vibe_schema import (
    DayConfig,
    HazeConfig,
    ImageConfig,
    LightFilterConfig,
    MoonConfig,
    NeonWindowsConfig,
    NightConfig,
    SkyConfig,
    SunConfig,
    VibeConfig,
)

_MUSIC_DIR: Path = Path(__file__).parents[3] / "assets" / "music"


@dataclass(frozen=True)
class Vibe:
    """The definition of one look: what it is called, plays, and starts out as.

    Attributes:
        name: Its key under ``[vibes]`` in a look file, in snake_case.
        description: One sentence on what it looks like, for its tooltip.
        song: The song it loops. A missing file means silence.
        starting_config: Its settings until the user changes them.
    """

    name: str
    description: str
    song: Path
    starting_config: VibeConfig

    @property
    def label(self) -> str:
        """Its name as menus show it."""
        return self.name.replace("_", " ").capitalize()

    def build_config(self) -> VibeConfig:
        """A copy of its starting settings, free to edit."""
        return copy.deepcopy(self.starting_config)


VAPORWAVE = Vibe(
    name="vaporwave",
    description="Pink and indigo, with a huge sun on the horizon.",
    # Copyrighted, so git ignores it.
    song=_MUSIC_DIR / "Home - Resonance.mp3",
    starting_config=VibeConfig(
        day=DayConfig(
            sun=SunConfig(
                height_deg=2.6, radius_deg=10.5, glow_color="#FF2896",
                top_color="#FF1E7E", middle_color="#FFA668", bottom_color="#FFDE8A",
            ),
            sky=SkyConfig(horizon="#CE1E96", middle="#560C9E", top="#1C0480"),
            haze=HazeConfig(near_color="#8A2AAE", far_color="#C8249C"),
        ),
        night=NightConfig(
            moon=MoonConfig(
                height_deg=13.0, radius_deg=6.0, glow=0.6, glow_color="#A04CF0", tint="#FFE0F4"),
            sky=SkyConfig(
                horizon="#6A1C9C", middle="#260C6C", top="#0A0434", height_deg=30.0, stars=10.0),
            haze=HazeConfig(near_color="#54209C", far_color="#6A1C9C"),
        ),
        lights=LightFilterConfig(
            shadow="#0C0726",
            warm_dim="#781080", warm_mid="#F02092", warm_bright="#FF7678", warm_hot="#FFE2B2",
            cool_dim="#2C2896", cool_mid="#2A7CE2", cool_bright="#48D6F5", cool_hot="#E2FAFF",
            walls="#301A68", roofs="#1C1046", outline="#C060FF",
        ),
    ),
)

CYBERPUNK = Vibe(
    name="cyberpunk",
    description="Navy blocks, cyan and orange streets, and neon windows.",
    # Ours, written by tools/write_night_grid.py.
    song=_MUSIC_DIR / "Night Grid.ogg",
    starting_config=VibeConfig(
        is_night=True,
        day=DayConfig(
            sun=SunConfig(
                height_deg=7.0, radius_deg=4.0, glow=0.6, glow_color="#FF9A4A",
                top_color="#FFE9B8", middle_color="#FFD088", bottom_color="#FFA55C",
            ),
            sky=SkyConfig(
                horizon="#E08A4E", middle="#3C7E92", top="#0E3A5C", height_deg=34.0, stars=0.0),
            haze=HazeConfig(
                amount=0.85, near_color="#3A7088", far_color="#D0864E"),
        ),
        night=NightConfig(
            moon=MoonConfig(
                height_deg=14.0, radius_deg=4.0, glow=0.5, glow_color="#1E8CC8", tint="#D4F2FF",
                phase=0.35),
            sky=SkyConfig(
                horizon="#0C3A60", middle="#081A3A", top="#040A1C", height_deg=26.0, stars=1.0),
            haze=HazeConfig(
                amount=0.85, near_color="#125078", far_color="#0E4268"),
        ),
        lights=LightFilterConfig(
            gain=1.15, split=0.5, shadow="#040A1A",
            warm_dim="#3A1410", warm_mid="#C8480E", warm_bright="#FF9226", warm_hot="#FFE6B0",
            cool_dim="#072C4C", cool_mid="#0A7FB4", cool_bright="#25DCF2", cool_hot="#DCFCFF",
            walls="#12264A", roofs="#0C1A36", outline="#3CB4E6",
        ),
        windows=NeonWindowsConfig(share=0.5),
        image=ImageConfig(contrast=1.05),
    ),
)

# In menu order.
VIBES: tuple[Vibe, ...] = (VAPORWAVE, CYBERPUNK)


def build_vibe_configs() -> dict[str, VibeConfig]:
    """Every vibe's starting settings, by name."""
    return {vibe.name: vibe.build_config() for vibe in VIBES}
