"""Synthesize the thunder of Studio's lightning.

Everything is computed here with numpy, no samples. A bolt is kilometers of
channel, and each stretch of it is heard later the farther away it is: thunder is
many short bangs, spread over seconds. Air swallows the high notes on the way, so
near thunder cracks and far thunder rumbles. Run from the project root to write
the sounds again:

    uv run python tools/write_thunder.py
"""

import subprocess
import sys
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import numpy as np

RATE = 44100
OUT = Path(__file__).parents[1] / "assets" / "sounds"
VARIANTS = 2
PEAK = 0.5  # -6 dB, so two at once don't clip


@dataclass(frozen=True)
class Band:
    """Thunder from one range of distances.

    Attributes:
        name: The middle of its file names.
        seconds: Length.
        bangs: Stretches of channel heard one by one.
        spread_s: How long the bangs keep coming, about.
        cutoff_hz: Above this the air has swallowed most of it.
        crack: Strength of the sharp first bang.
    """

    name: str
    seconds: float
    bangs: int
    spread_s: float
    cutoff_hz: float
    crack: float


BANDS = (
    Band("near", 7.0, 90, 1.6, 2600.0, 1.0),
    Band("middle", 9.0, 70, 2.6, 420.0, 0.15),
    Band("far", 11.0, 60, 3.6, 130.0, 0.0),
)


def low_pass(sound: np.ndarray, cutoff_hz: float, order: int) -> np.ndarray:
    """A sound without what is above a frequency."""
    hertz = np.fft.rfftfreq(len(sound), 1.0 / RATE)
    keep = 1.0 / np.sqrt(1.0 + (hertz / cutoff_hz) ** (2 * order))
    keep *= hertz**2 / (hertz**2 + 22.0**2)  # nothing below what speakers play
    return np.fft.irfft(np.fft.rfft(sound) * keep, len(sound))


def make_bang(rng: np.random.Generator, seconds: float) -> np.ndarray:
    """One stretch of channel: a pressure jump that falls through zero, and its noise."""
    time = np.arange(int(seconds * 5 * RATE)) / RATE
    wave_ = (1.0 - time / seconds) * np.exp(-2.0 * time / seconds)
    return wave_ + 0.6 * rng.standard_normal(len(time)) * np.exp(-3.0 * time / seconds)


def make_thunder(band: Band, rng: np.random.Generator) -> np.ndarray:
    """One thunder, (N, 2) from -PEAK to PEAK."""
    count = int(band.seconds * RATE)
    sides = np.zeros((2, count))
    starts = np.sort(rng.gamma(1.3, band.spread_s / 1.3, band.bangs))
    for start in starts:
        bang = make_bang(rng, rng.uniform(0.008, 0.05))
        loud = rng.lognormal(0.0, 0.7) * np.exp(-start / band.spread_s)
        for side, gain in enumerate(rng.uniform(0.5, 1.0, 2)):
            first = int((start + 0.004 * side) * RATE)
            part = bang[: max(count - first, 0)]
            sides[side, first : first + len(part)] += gain * loud * part
    out = np.stack([low_pass(side, band.cutoff_hz, 2) for side in sides])
    # The land around answers with a long low roll.
    time = np.arange(count) / RATE
    roll = np.minimum(time / 0.4, 1.0) * np.exp(-time / (0.45 * band.spread_s + 0.8))
    for side in range(2):
        noise = low_pass(rng.standard_normal(count), min(band.cutoff_hz, 160.0), 2)
        swell = 1.0 + 0.7 * low_pass(rng.standard_normal(count), 60.0, 1) / 0.05
        out[side] = out[side] / np.abs(out[side]).max() + 0.45 * roll * noise / noise.std() * 0.3 * np.clip(swell, 0.3, 2.0)
    if band.crack:
        crack = make_bang(rng, 0.012)
        out[:, : len(crack)] += band.crack * low_pass(np.pad(crack, (0, count - len(crack))), 9000.0, 1)[: len(crack)]
    out *= np.minimum(1.0, (band.seconds - time) / 1.5)
    out = np.tanh(1.6 * out / np.quantile(np.abs(out), 0.9995))
    return (PEAK * out / np.abs(out).max()).T


def write_ogg(sound: np.ndarray, path: Path) -> None:
    """Write (N, 2) samples as Ogg Vorbis."""
    samples = (sound * 32767).astype("<i2")
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "sound.wav"
        with wave.open(str(wav), "wb") as file:
            file.setnchannels(2)
            file.setsampwidth(2)
            file.setframerate(RATE)
            file.writeframes(samples.tobytes())
        subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(wav),
             "-c:a", "libvorbis", "-q:a", "4", str(path)],
            check=True)


def main() -> int:
    """Write every thunder."""
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1752)
    for band in BANDS:
        for number in range(1, VARIANTS + 1):
            path = OUT / f"thunder_{band.name}_{number}.ogg"
            write_ogg(make_thunder(band, rng), path)
            print(f"{path}: {band.seconds:.0f} s, {path.stat().st_size / 1e3:.0f} kB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
