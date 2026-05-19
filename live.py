"""Live, low-latency mode: play the backing and judge your pitch in real time.

How it works:
  - We load the backing file once and pre-compute its f0 contour offline (fast).
  - We start a *single* duplex stream (output = backing samples, input = your mic).
  - Every block (~46 ms by default), we estimate your block's pitch with a
    single autocorrelation (no pyin/CREPE — those need long buffers and add
    100s of ms of latency), look up the backing's f0 at the same time index,
    and print a one-line verdict.
  - On exit (Ctrl-C), prints a session summary + worst moments.

Latency budget at 22.05 kHz, blocksize 1024:
    output buffer = ~46 ms
    input  buffer = ~46 ms
    pitch estimate per block = ~1 ms
    -> total mouth-to-feedback ≈ 90–100 ms, dominated by audio I/O.
"""
from __future__ import annotations

import sys
import time
import threading
from collections import deque
from dataclasses import dataclass

import numpy as np

from .pitch import (
    PitchTrack, track_pitch, hz_to_midi, midi_to_hz, midi_to_name, cents_off,
)
from .tuner import estimate_f0_block


@dataclass
class LiveMoment:
    t: float
    target_hz: float
    sung_hz: float
    cents: float


def run_live(
    backing_path: str,
    sr: int = 22050,
    blocksize: int = 1024,
    cents_tolerance: float = 50.0,
    input_device: int | str | None = None,
    output_device: int | str | None = None,
    mic_gain: float = 1.0,
    pre_engine: str = "pyin",
):
    """Play `backing_path` and listen on the mic. Print per-block verdicts."""
    import sounddevice as sd
    from .analyzer import load_mono

    print(f"Loading and pre-analyzing backing: {backing_path}", file=sys.stderr)
    backing, sr = load_mono(backing_path, target_sr=sr)
    pt_b = track_pitch(backing, sr, hop=blocksize, engine=pre_engine)
    # uniform-grid lookup
    backing_f0 = pt_b.f0
    backing_dt = blocksize / sr

    print(f"Streaming. Backing length {len(backing)/sr:.1f}s. "
          f"Block {blocksize} samples (~{1000*blocksize/sr:.0f} ms). "
          f"Tolerance ±{cents_tolerance:.0f}¢. Ctrl-C to stop.", file=sys.stderr)

    # output cursor (sample index into backing)
    out_idx = {"i": 0}
    history: deque[LiveMoment] = deque(maxlen=20000)
    lock = threading.Lock()

    def cb(indata, outdata, frames, time_info, status):
        if status:
            print(status, file=sys.stderr)

        i = out_idx["i"]
        end = i + frames
        chunk = backing[i:end]
        if len(chunk) < frames:
            outdata[:len(chunk), 0] = chunk
            outdata[len(chunk):, 0] = 0.0
            raise sd.CallbackStop
        else:
            outdata[:, 0] = chunk
        out_idx["i"] = end

        # which backing-pitch frame are we at?
        block_t = (i + frames // 2) / sr
        b_idx = int(block_t / backing_dt)
        if b_idx >= len(backing_f0):
            return
        target_hz = backing_f0[b_idx]

        mic = indata[:, 0] if indata.ndim > 1 else indata[:]
        if mic_gain != 1.0:
            mic = mic * mic_gain
        f0, conf = estimate_f0_block(mic, sr)

        if f0 <= 0 or np.isnan(target_hz):
            sys.stdout.write(f"\r[{block_t:6.2f}s] {'(no pitch / no target)':<60}")
            sys.stdout.flush()
            return

        c = cents_off(f0, target_hz)
        target_note = midi_to_name(hz_to_midi(np.array([target_hz]))[0])
        sung_note   = midi_to_name(hz_to_midi(np.array([f0]))[0])
        verdict = "OK" if abs(c) <= cents_tolerance else (
            "wrong-note" if abs(c) > 200 else
            ("flat " if c < 0 else "sharp")
        )
        sys.stdout.write(
            f"\r[{block_t:6.2f}s] target {target_note:<4} you {sung_note:<4} "
            f"{c:+6.1f}¢  {verdict:<10}"
        )
        sys.stdout.flush()

        with lock:
            history.append(LiveMoment(t=block_t, target_hz=float(target_hz),
                                      sung_hz=float(f0), cents=float(c)))

    try:
        with sd.Stream(channels=1, samplerate=sr, blocksize=blocksize,
                       dtype="float32", callback=cb,
                       device=(input_device, output_device)):
            try:
                # block until backing finishes (CallbackStop) or Ctrl-C
                while out_idx["i"] < len(backing):
                    time.sleep(0.1)
            except KeyboardInterrupt:
                pass
    finally:
        print()
        _print_session_summary(list(history), cents_tolerance)


def _print_session_summary(moments: list[LiveMoment], tol: float):
    if not moments:
        print("No pitched moments captured.", file=sys.stderr)
        return
    cents = np.array([m.cents for m in moments])
    n = len(cents)
    in_tune = int(np.sum(np.abs(cents) <= tol))
    flat    = int(np.sum(cents < -tol))
    sharp   = int(np.sum(cents >  tol))
    print(f"\nSession: {n} pitched blocks   in-tune {in_tune} ({100*in_tune/n:.0f}%)   "
          f"flat {flat}   sharp {sharp}   median {np.median(cents):+.1f}¢   "
          f"mean |cents| {np.mean(np.abs(cents)):.1f}")
    # worst 5 moments by |cents|, suppressing duplicates within 0.5s
    worst = sorted(moments, key=lambda m: -abs(m.cents))
    picked: list[LiveMoment] = []
    for m in worst:
        if all(abs(m.t - p.t) > 0.5 for p in picked):
            picked.append(m)
        if len(picked) == 5:
            break
    print("Worst moments:")
    for m in sorted(picked, key=lambda m: m.t):
        tn = midi_to_name(hz_to_midi(np.array([m.target_hz]))[0])
        sn = midi_to_name(hz_to_midi(np.array([m.sung_hz]))[0])
        print(f"  [{m.t:6.2f}s] target {tn:<4} you {sn:<4} {m.cents:+6.1f}¢")
