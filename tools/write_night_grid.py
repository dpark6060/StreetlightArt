"""Synthesize "Night Grid", the song of Studio's Cyberpunk vibe.

Everything is computed here with numpy, no samples: a dark synthwave loop in F
minor at 100 bpm. Echoes and reverb wrap around the ends, so it loops without a
seam. Run from the project root to write the song again:

    uv run python tools/write_night_grid.py
"""

import subprocess
import sys
import tempfile
import wave
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np

RATE = 44100
BPM = 100.0
STEP = 60.0 / BPM / 4.0  # one 16th note, seconds
BAR = 16 * STEP
BARS = 56
OUT = Path(__file__).parents[1] / "assets" / "music" / "Night Grid.ogg"

# Two bars each: root (MIDI) and chord tones. Fm9, Dbmaj7, Bbm9, C7.
CHORDS = [
    (29, (53, 56, 60, 63, 67)),
    (25, (53, 56, 60, 61, 65)),
    (34, (53, 56, 58, 61, 72)),
    (24, (52, 55, 58, 60, 67)),
]
# Bars each part plays in, as (first, last + 1).
PARTS = {
    "pad": [(0, 56)],
    "arp": [(4, 32), (36, 56)],
    "bass": [(8, 32), (40, 56)],
    "kick": [(8, 32), (40, 54)],
    "snare": [(12, 32), (40, 54)],
    "hats": [(12, 32), (38, 54)],
    "lead": [(16, 32), (44, 52)],
}
# (step in an 8 bar phrase, length in steps, MIDI note)
LEAD = [
    (0, 10, 72), (10, 2, 75), (12, 4, 79), (16, 12, 77), (28, 4, 75),
    (32, 10, 73), (42, 2, 75), (44, 4, 77), (48, 14, 72),
    (64, 10, 73), (74, 2, 75), (76, 4, 77), (80, 8, 80), (88, 8, 77),
    (96, 12, 79), (108, 4, 77), (112, 12, 76), (124, 4, 70),
]
ARP = (0, 2, 4, 1, 3, 4, 2, 3, 0, 2, 4, 3, 1, 4, 2, 3)
BASS = (0, 0, 12, 0, 0, 0, 12, 0, 0, 0, 12, 0, 0, 7, 12, 10)

rng = np.random.default_rng(2077)
total = int(round(BARS * BAR * RATE))


def in_part(part: str, bar: int) -> bool:
    """True when a part plays in a bar."""
    return any(first <= bar < last for first, last in PARTS[part])


@lru_cache(maxsize=None)
def saw(note: float, seconds: float, attack: float, decay: float, low: float, high: float) -> np.ndarray:
    """A saw note whose low-pass filter falls from high to low (Hz) over decay seconds."""
    time = np.arange(int(seconds * RATE)) / RATE
    freq = 440.0 * 2.0 ** ((note - 69.0) / 12.0)
    cutoff = low + (high - low) * np.exp(-time / decay)
    out = np.zeros(len(time))
    for k in range(1, max(int(min(14000.0, 6.0 * high) / freq), 1) + 1):
        out += np.sin(2 * np.pi * k * freq * time + k) / k / np.sqrt(1.0 + (k * freq / cutoff) ** 4)
    release = np.minimum(1.0, (time[-1] - time) / min(0.03, seconds / 4))
    return out * np.minimum(1.0, time / attack) * release


def add(track: np.ndarray, sound: np.ndarray, seconds: float, gain: float = 1.0) -> None:
    """Mix a sound into a track, wrapping past the end."""
    places = (int(round(seconds * RATE)) + np.arange(len(sound))) % total
    track[places] += gain * sound


def echo(track: np.ndarray, steps: float, feedback: float, times: int = 6) -> np.ndarray:
    """Fading repeats of a track."""
    shift = int(round(steps * STEP * RATE))
    return sum(feedback**i * np.roll(track, i * shift) for i in range(1, times))


def reverb(track: np.ndarray, seconds: float, darkness: float) -> np.ndarray:
    """A hall: the track convolved, around the loop, with fading noise."""
    time = np.arange(int(2 * seconds * RATE)) / RATE
    tail = rng.standard_normal(len(time)) * np.exp(-5.0 * time / seconds) * np.minimum(1.0, time / 0.02)
    tail /= np.sqrt((tail**2).sum())
    spectrum = np.fft.rfft(track) * np.fft.rfft(tail, total)
    hertz = np.fft.rfftfreq(total, 1.0 / RATE)
    spectrum *= (hertz / (hertz + 180.0)) / (1.0 + (hertz / darkness) ** 2)
    return np.fft.irfft(spectrum, total)


def noise_hit(seconds: float, decay: float, low: float, high: float) -> np.ndarray:
    """Fading noise between two frequencies (Hz)."""
    count = int(seconds * RATE)
    spectrum = np.fft.rfft(rng.standard_normal(count))
    hertz = np.fft.rfftfreq(count, 1.0 / RATE)
    spectrum *= (hertz > low) * (hertz < high)
    out = np.fft.irfft(spectrum, count)
    return out / np.abs(out).max() * np.exp(-np.arange(count) / RATE / decay)


def make_kick() -> np.ndarray:
    """A sine falling from 160 to 45 Hz."""
    time = np.arange(int(0.4 * RATE)) / RATE
    phase = 2 * np.pi * (45.0 * time + 115.0 * 0.035 * (1 - np.exp(-time / 0.035)))
    return np.tanh(1.8 * np.sin(phase) * np.exp(-time / 0.13)) * np.minimum(1.0, (0.4 - time) / 0.05)


def make_snare() -> np.ndarray:
    """Noise over a short 190 Hz tone, cut off like a gated 80s reverb."""
    noise = noise_hit(0.34, 0.3, 400.0, 9000.0)
    time = np.arange(len(noise)) / RATE
    gate = np.minimum(1.0, np.maximum(0.0, (0.26 - time) / 0.04))
    return (0.7 * noise * gate + 0.8 * np.sin(2 * np.pi * 190.0 * time) * np.exp(-time / 0.07))


def compose() -> np.ndarray:
    """The whole song, (N, 2) in -1 to 1."""
    names = ("pad_l", "pad_r", "arp", "bass", "kick", "snare", "hats", "lead", "pump")
    tracks = {name: np.zeros(total) for name in names}
    kick, snare = make_kick(), make_snare()
    hat, open_hat = noise_hit(0.08, 0.02, 7000.0, 15000.0), noise_hit(0.3, 0.1, 6500.0, 15000.0)
    pump = np.exp(-np.arange(int(4 * STEP * RATE)) / RATE / 0.12)  # how far a kick ducks the rest

    for bar in range(BARS):
        start = bar * BAR
        root, tones = CHORDS[bar // 2 % 4]
        if bar % 2 == 0:
            for tone in tones:
                for side, cents in (("pad_l", -0.07), ("pad_r", 0.07), ("pad_l", 0.02), ("pad_r", -0.03)):
                    add(tracks[side], saw(tone + cents, 2 * BAR + 0.4, 0.7, 2.0, 500.0, 1100.0), start, 0.1)
        # The arpeggio's filter opens over each eight bars.
        bright = 900.0 + 350.0 * (bar % 8)
        for step in range(16):
            at = start + step * STEP
            if in_part("arp", bar):
                note = tones[ARP[step]] + 12
                add(tracks["arp"], saw(note, 1.6 * STEP, 0.003, 0.07, 350.0, bright), at,
                    0.3 if step % 4 else 0.42)
            if in_part("bass", bar):
                note = root + BASS[step]
                for cents in (-0.06, 0.06):
                    add(tracks["bass"], saw(note + cents, 0.92 * STEP, 0.004, 0.09, 180.0, 1300.0), at, 0.4)
            if in_part("kick", bar) and step % 4 == 0:
                add(tracks["kick"], kick, at)
                add(tracks["pump"], pump, at)
            if in_part("snare", bar) and (step in (4, 12) or (bar % 8 == 7 and step in (14, 15))):
                add(tracks["snare"], snare, at)
            if in_part("hats", bar):
                add(tracks["hats"], open_hat if step % 4 == 2 else hat, at, (1.0, 0.45, 0.8, 0.45)[step % 4])

    for first, last in PARTS["lead"]:
        for bar in range(first, last, 8):
            for step, length, note in LEAD:
                for cents in (-0.08, 0.0, 0.08):
                    add(tracks["lead"], saw(note + cents, length * STEP, 0.03, 0.5, 1100.0, 2600.0),
                        bar * BAR + step * STEP, 0.16)

    duck = 1.0 - 0.6 * np.minimum(tracks["pump"], 1.0)
    arp, lead, bass = tracks["arp"], tracks["lead"], np.tanh(1.5 * tracks["bass"])
    wet = arp + 1.2 * lead + 0.5 * (tracks["pad_l"] + tracks["pad_r"])
    sides = []
    for pad, turn in ((tracks["pad_l"], 1.0), (tracks["pad_r"], -1.0)):
        arp_side = 0.5 * arp * (1.0 + 0.25 * turn) + 0.4 * echo(arp, 3.0 + turn, 0.5)
        lead_side = 0.75 * lead + 0.35 * echo(lead, 6.0 + turn, 0.45)
        hall = reverb(wet, 3.2, 3500.0)
        room = reverb(tracks["snare"], 0.9, 5000.0)
        sides.append(
            duck * (1.1 * pad + 1.0 * arp_side + 1.4 * lead_side + 0.36 * bass + 0.7 * hall)
            + 0.62 * tracks["kick"] + 0.5 * tracks["snare"] + 0.15 * room
            + (0.2 + 0.04 * turn) * tracks["hats"])
    mix = np.stack(sides, axis=1)
    mix = np.tanh(1.1 * mix / np.quantile(np.abs(mix), 0.995))
    return 0.89 * mix / np.abs(mix).max()


def main() -> int:
    """Write the song as Ogg Vorbis, which loops without the gap MP3 adds."""
    samples = (compose() * 32767).astype("<i2")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "song.wav"
        with wave.open(str(wav), "wb") as file:
            file.setnchannels(2)
            file.setsampwidth(2)
            file.setframerate(RATE)
            file.writeframes(samples.tobytes())
        subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(wav),
             "-c:a", "libvorbis", "-q:a", "6", "-metadata", "title=Night Grid", str(OUT)],
            check=True)
    print(f"{OUT}: {len(samples) / RATE:.1f} s, {OUT.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
