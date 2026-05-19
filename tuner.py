"""Live tuner + analyzer of a tuning-exercise recording.

Tuner: reads from default mic in small blocks (~1024 samples @ 22050 Hz ≈ 46 ms)
and prints note + cents in real time. Low latency by design — we use a single
autocorrelation per block instead of pyin/CREPE (those need long buffers).
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass

import numpy as np

from .pitch import (
    A4_HZ, hz_to_midi, midi_to_hz, midi_to_name, cents_off,
    snap_to_scale, parse_key, scale_pcs,
)


# ----- low-latency single-block pitch via parabolic-interpolated autocorr -----

def estimate_f0_block(
    block: np.ndarray,
    sr: int,
    fmin: float = 65.0,
    fmax: float = 1000.0,
    rms_gate: float = 0.005,
) -> tuple[float, float]:
    """Return (f0_hz, confidence in [0,1]). 0,0 if unvoiced/silent."""
    x = np.asarray(block, dtype=np.float32)
    if x.size == 0:
        return 0.0, 0.0
    rms = float(np.sqrt(np.mean(x * x)))
    if rms < rms_gate:
        return 0.0, 0.0

    x = x - x.mean()
    # autocorrelation via FFT
    n = 1 << (int(np.ceil(np.log2(2 * len(x)))))
    X = np.fft.rfft(x, n=n)
    r = np.fft.irfft(X * np.conj(X), n=n)[: len(x)]
    if r[0] <= 0:
        return 0.0, 0.0

    min_lag = max(2, int(sr / fmax))
    max_lag = min(len(r) - 2, int(sr / fmin))
    if max_lag <= min_lag:
        return 0.0, 0.0

    seg = r[min_lag:max_lag]
    peak = int(np.argmax(seg)) + min_lag
    # parabolic interpolation around the peak
    if 1 <= peak < len(r) - 1:
        a, b, c = r[peak - 1], r[peak], r[peak + 1]
        denom = (a - 2 * b + c)
        delta = 0.5 * (a - c) / denom if denom != 0 else 0.0
        peak_f = peak + delta
    else:
        peak_f = float(peak)

    f0 = sr / peak_f
    conf = float(r[peak] / r[0])  # 0..1, normalized autocorr
    if conf < 0.3:
        return 0.0, 0.0
    return float(f0), conf


# ------------------------------ live tuner ------------------------------

def run_tuner(
    sr: int = 22050,
    block_ms: float = 46.0,
    key: str | None = None,
    device: int | str | None = None,
):
    """Print note + cents-off in real time. Ctrl-C to stop."""
    import sounddevice as sd

    block = max(256, int(sr * block_ms / 1000))
    print(f"Tuner running @ {sr} Hz, block {block} samples (~{1000*block/sr:.0f} ms)."
          f"{'  Key='+key if key else ''}  Ctrl-C to stop.", file=sys.stderr)

    bar_w = 41  # odd so center is exact
    center = bar_w // 2

    def cb(indata, frames, time_info, status):
        if status:
            print(status, file=sys.stderr)
        mono = indata[:, 0] if indata.ndim > 1 else indata
        f0, conf = estimate_f0_block(mono, sr)
        if f0 <= 0:
            sys.stdout.write("\r" + " " * 70 + "\r…")
            sys.stdout.flush()
            return
        midi = hz_to_midi(np.array([f0]))[0]
        if key:
            target_midi = snap_to_scale(midi, key)
        else:
            target_midi = float(round(midi))
        target_hz = midi_to_hz(target_midi)
        cents = cents_off(f0, target_hz)
        # bar
        bar = ["-"] * bar_w
        bar[center] = "|"
        pos = int(round(center + cents / 50.0 * center))
        pos = max(0, min(bar_w - 1, pos))
        bar[pos] = "●"
        sys.stdout.write(
            f"\r{midi_to_name(target_midi):<4} "
            f"{f0:7.2f} Hz  {cents:+6.1f}¢  [{''.join(bar)}]  conf {conf:.2f}"
        )
        sys.stdout.flush()

    with sd.InputStream(channels=1, samplerate=sr, blocksize=block,
                        callback=cb, device=device):
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print()
            print("Tuner stopped.", file=sys.stderr)


# --------------------- analyze a tuning-exercise recording ---------------------

@dataclass
class TuningEvent:
    start: float
    end: float
    target_note: str
    median_cents_off: float
    stability_cents: float   # std-dev of cents during the held note
    rating: str              # "in-tune" | "close" | "off"


def analyze_tuning_recording(
    path: str,
    key: str | None = None,
    sr: int = 22050,
    min_note_seconds: float = 0.5,
    cents_tolerance: float = 25.0,   # tighter than song mode — these are deliberate sustains
    engine: str = "pyin",
) -> dict:
    """Find each sustained note, snap to scale (if --key) or nearest semitone,
    report median cents-off and stability."""
    from .analyzer import load_mono
    from .pitch import track_pitch

    y, sr = load_mono(path, target_sr=sr)
    pt = track_pitch(y, sr, engine=engine)

    midi = hz_to_midi(pt.f0)
    voiced = ~np.isnan(midi)

    # Group consecutive voiced frames whose rounded midi is stable
    events: list[TuningEvent] = []
    i, n = 0, len(midi)
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i
        anchor = round(midi[i])
        while j < n and voiced[j] and abs(round(midi[j]) - anchor) <= 1:
            j += 1
        t0, t1 = pt.times[i], pt.times[j - 1]
        if (t1 - t0) >= min_note_seconds:
            seg_hz = pt.f0[i:j]
            seg_midi = midi[i:j]
            sung_med_midi = float(np.nanmedian(seg_midi))
            target_midi = snap_to_scale(sung_med_midi, key) if key else float(round(sung_med_midi))
            target_hz = midi_to_hz(target_midi)
            cents = 1200.0 * np.log2(seg_hz / target_hz)
            med = float(np.nanmedian(cents))
            stab = float(np.nanstd(cents))
            if abs(med) <= cents_tolerance and stab <= 20:
                rating = "in-tune"
            elif abs(med) <= 2 * cents_tolerance:
                rating = "close"
            else:
                rating = "off"
            events.append(TuningEvent(
                start=round(float(t0), 3),
                end=round(float(t1), 3),
                target_note=midi_to_name(target_midi),
                median_cents_off=round(med, 1),
                stability_cents=round(stab, 1),
                rating=rating,
            ))
        i = j

    return {
        "engine": engine,
        "key": key,
        "cents_tolerance": cents_tolerance,
        "events": [e.__dict__ for e in events],
        "summary": {
            "total_notes": len(events),
            "in_tune": sum(e.rating == "in-tune" for e in events),
            "close": sum(e.rating == "close"   for e in events),
            "off":   sum(e.rating == "off"     for e in events),
        },
    }


def format_tuning_report(report: dict) -> str:
    lines = [f"Tuning analysis  engine={report['engine']}  key={report.get('key') or '(chromatic)'}",
             f"Tolerance: ±{report['cents_tolerance']}¢   Notes: {report['summary']['total_notes']}"
             f"   in-tune={report['summary']['in_tune']}"
             f"   close={report['summary']['close']}"
             f"   off={report['summary']['off']}",
             "-" * 72]
    for e in report["events"]:
        lines.append(f"[{e['start']:>6.2f}s – {e['end']:>6.2f}s] "
                     f"{e['target_note']:<4} {e['median_cents_off']:+6.1f}¢ "
                     f"(stability ±{e['stability_cents']:.1f}¢)  {e['rating']}")
    return "\n".join(lines)
