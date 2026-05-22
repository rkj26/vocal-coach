"""Pitch detection + music helpers shared by all modes.

Default engine is librosa.pyin (pure-Python, no GPU). CREPE is optional and
heavier but more accurate; enable with engine="crepe".
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

A4_HZ = 440.0
NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Major/minor scale intervals (semitones from the root)
SCALE_INTERVALS = {
    "maj": (0, 2, 4, 5, 7, 9, 11),
    "min": (0, 2, 3, 5, 7, 8, 10),
}


def hz_to_midi(hz: np.ndarray | float) -> np.ndarray | float:
    hz = np.asarray(hz, dtype=float)
    out = np.full_like(hz, np.nan, dtype=float)
    mask = hz > 0
    out[mask] = 69.0 + 12.0 * np.log2(hz[mask] / A4_HZ)
    return out if out.shape else float(out)


def midi_to_hz(midi: float) -> float:
    return A4_HZ * (2.0 ** ((midi - 69.0) / 12.0))


def midi_to_name(midi: float) -> str:
    if not np.isfinite(midi):
        return "—"
    m = int(round(midi))
    return f"{NOTE_NAMES_SHARP[m % 12]}{m // 12 - 1}"


def cents_off(hz: float, target_hz: float) -> float:
    if hz <= 0 or target_hz <= 0:
        return float("nan")
    return 1200.0 * math.log2(hz / target_hz)


def parse_key(key: str) -> tuple[int, str]:
    """'Dmaj' / 'F#min' / 'Bb min' / 'Bbm' -> (root_pc, mode)."""
    s = key.replace(" ", "").lower()
    # Check longest suffix first so 'minor' isn't eaten by the 'm' rule.
    if s.endswith("major"):
        mode, root = "maj", s[:-5]
    elif s.endswith("maj"):
        mode, root = "maj", s[:-3]
    elif s.endswith("minor"):
        mode, root = "min", s[:-5]
    elif s.endswith("min"):
        mode, root = "min", s[:-3]
    elif s.endswith("m") and len(s) > 1:
        mode, root = "min", s[:-1]
    else:
        raise ValueError(f"Cannot parse key: {key!r}. Try e.g. Dmaj, F#min, Bbm")
    table = {"c":0,"c#":1,"db":1,"d":2,"d#":3,"eb":3,"e":4,"f":5,
             "f#":6,"gb":6,"g":7,"g#":8,"ab":8,"a":9,"a#":10,"bb":10,"b":11}
    if root not in table:
        raise ValueError(f"Unknown root note in key: {root!r}")
    return table[root], mode


def scale_pcs(key: str) -> set[int]:
    root, mode = parse_key(key)
    return {(root + i) % 12 for i in SCALE_INTERVALS[mode]}


def snap_to_scale(midi: float, key: str) -> float:
    """Nearest in-key MIDI note to the (possibly fractional) input midi.

    Searches candidates within ±6 semitones of the input and picks the closest
    scale note. Ties (equidistant) are broken by preferring the candidate whose
    cents distance from the actual sung pitch is smaller — for an integer input
    this falls through to the upper note, matching musical intuition that a
    "neutral" pitch between two scale notes resolves upward.
    """
    if not np.isfinite(midi):
        return float("nan")
    pcs = scale_pcs(key)
    base = int(round(midi))
    best = None
    best_dist = float("inf")
    # Iterate from -6..+6; on equal distance, prefer the upward (higher) note
    # since unsure singers tend to land flat — nudge them up.
    for d in range(-6, 7):
        cand = base + d
        if cand % 12 in pcs:
            dist = abs(cand - midi)
            if dist < best_dist or (dist == best_dist and cand > (best or -10**9)):
                best_dist = dist
                best = cand
    return float(best) if best is not None else float(base)


# ------------------------------ pitch tracking ------------------------------

@dataclass
class PitchTrack:
    times: np.ndarray   # seconds, shape (T,)
    f0: np.ndarray      # Hz, NaN where unvoiced, shape (T,)
    voiced: np.ndarray  # bool, shape (T,)
    sr: int
    hop: int


def track_pitch(
    y: np.ndarray,
    sr: int,
    hop: int = 256,
    fmin: float = 65.0,
    fmax: float = 1000.0,
    engine: str = "pyin",
) -> PitchTrack:
    """Frame-wise f0 estimate."""
    y = np.asarray(y, dtype=np.float32)
    if engine == "pyin":
        import librosa
        f0, voiced, _vp = librosa.pyin(
            y, sr=sr, fmin=fmin, fmax=fmax, hop_length=hop, fill_na=np.nan
        )
        times = librosa.times_like(f0, sr=sr, hop_length=hop)
        return PitchTrack(times=times, f0=f0, voiced=voiced.astype(bool), sr=sr, hop=hop)

    if engine == "crepe":
        import crepe
        step_ms = 1000.0 * hop / sr
        time, freq, conf, _ = crepe.predict(y, sr, step_size=step_ms, viterbi=True, verbose=0)
        voiced = conf > 0.5
        f0 = np.where(voiced, freq, np.nan)
        return PitchTrack(times=time, f0=f0, voiced=voiced, sr=sr, hop=hop)

    raise ValueError(f"Unknown engine: {engine}")
