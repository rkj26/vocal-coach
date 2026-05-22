"""Voice-quality analysis: vibrato, timing, breath support, tone.

Everything here is classical DSP — no ML models, no extra heavy deps beyond
librosa/scipy which are already required. The aim is interpretable numbers
plus per-region practice suggestions, comparable to what `analyze` does for
pitch but for the things pitch alone can't see.

What each metric measures and how:

- vibrato: bandpass the f0 contour (4–8 Hz) over each sustained note, report
  rate (Hz) and depth (cents). A trained voice usually sits around 5–7 Hz at
  30–80 cents; flatter than that = no vibrato (not necessarily bad); wider =
  wobble.

- timing: librosa.onset on both tracks, greedy nearest-onset matching, report
  signed lag in ms per matched onset and an aggregate drag/rush bias.

- breath support: RMS envelope of the vocal in dB over each sustained note.
  Fit a line; the slope (dB/s) is the support number — strongly negative =
  support fading mid-note.

- tone: spectral centroid (brightness) and harmonic-to-noise ratio (clarity)
  computed per voiced frame on both tracks; report median deltas (vocal minus
  backing). Centroid is in Hz; HNR is in dB. Differences are flagged when
  they exceed thresholds calibrated for vocal-range audio.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import json

import numpy as np

from .pitch import PitchTrack, track_pitch, hz_to_midi, midi_to_name
from .analyzer import load_mono


# ---------------------------------------------------------------- vibrato

@dataclass
class VibratoNote:
    start: float
    end: float
    note: str
    rate_hz: float          # vibrato frequency
    depth_cents: float      # half peak-to-peak in cents
    rating: str             # "none" | "shallow" | "good" | "wobble"


def _segments_of_sustained_notes(pt: PitchTrack, min_seconds: float = 0.4) -> list[tuple[int, int]]:
    """Return [(i, j)] index ranges where f0 is voiced and stays within ~1 semitone."""
    midi = hz_to_midi(pt.f0)
    voiced = ~np.isnan(midi)
    out: list[tuple[int, int]] = []
    i, n = 0, len(midi)
    dt = float(np.median(np.diff(pt.times))) if len(pt.times) > 1 else 0.01
    min_frames = max(2, int(min_seconds / dt))
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i
        anchor = round(midi[i])
        while j < n and voiced[j] and abs(round(midi[j]) - anchor) <= 1:
            j += 1
        if (j - i) >= min_frames:
            out.append((i, j))
        i = j
    return out


def measure_vibrato(pt: PitchTrack) -> list[VibratoNote]:
    """For each sustained note, estimate vibrato rate and depth."""
    notes: list[VibratoNote] = []
    if len(pt.times) < 2:
        return notes
    dt = float(np.median(np.diff(pt.times)))
    sr_f0 = 1.0 / dt

    for i, j in _segments_of_sustained_notes(pt):
        f0_seg = pt.f0[i:j].astype(float)
        if np.any(np.isnan(f0_seg)):
            # fill internal NaNs by linear interp so the FFT isn't garbage
            idx = np.arange(len(f0_seg))
            ok = ~np.isnan(f0_seg)
            if ok.sum() < 4:
                continue
            f0_seg = np.interp(idx, idx[ok], f0_seg[ok])
        # convert to cents around the segment median, detrend slow drift
        med_hz = float(np.median(f0_seg))
        cents = 1200.0 * np.log2(f0_seg / med_hz)
        # slow detrend: subtract a 3-point moving median, then a quadratic fit
        x = np.arange(len(cents)) * dt
        coef = np.polyfit(x, cents, 2)
        cents -= np.polyval(coef, x)

        # FFT magnitude, look for peak in 3–9 Hz band
        n = len(cents)
        window = np.hanning(n)
        spec = np.abs(np.fft.rfft(cents * window))
        freqs = np.fft.rfftfreq(n, d=dt)
        band = (freqs >= 3.0) & (freqs <= 9.0)
        if not np.any(band):
            continue
        peak_idx = int(np.argmax(spec[band]))
        rate = float(freqs[band][peak_idx])
        # depth ≈ amplitude of that sinusoid in cents; window correction ~2
        depth = float(2.0 * spec[band][peak_idx] / (n / 2))

        if depth < 15:
            rating = "none"
        elif depth < 35:
            rating = "shallow"
        elif depth <= 100:
            rating = "good"
        else:
            rating = "wobble"

        notes.append(VibratoNote(
            start=round(float(pt.times[i]), 3),
            end=round(float(pt.times[j - 1]), 3),
            note=midi_to_name(hz_to_midi(med_hz)),
            rate_hz=round(rate, 2),
            depth_cents=round(depth, 1),
            rating=rating,
        ))
    return notes


# ---------------------------------------------------------------- timing

@dataclass
class TimingEvent:
    backing_t: float
    vocal_t: float
    lag_ms: float       # vocal minus backing (positive = late/dragging)


def measure_timing(
    backing: np.ndarray, vocal: np.ndarray, sr: int,
    match_window_ms: float = 250.0,
) -> dict:
    """Return per-onset lag and aggregate bias.

    Greedy nearest-onset matching within a +/- match_window_ms window. Unmatched
    onsets on either side are dropped from the lag list but counted.
    """
    import librosa
    o_b = librosa.onset.onset_detect(y=backing, sr=sr, units="time", backtrack=True)
    o_v = librosa.onset.onset_detect(y=vocal,   sr=sr, units="time", backtrack=True)
    win = match_window_ms / 1000.0

    events: list[TimingEvent] = []
    used = np.zeros(len(o_v), dtype=bool)
    for t_b in o_b:
        # nearest unused vocal onset within window
        if len(o_v) == 0:
            break
        diffs = o_v - t_b
        cand_mask = (~used) & (np.abs(diffs) <= win)
        if not np.any(cand_mask):
            continue
        cand_idx = np.where(cand_mask)[0]
        k = cand_idx[np.argmin(np.abs(diffs[cand_idx]))]
        used[k] = True
        events.append(TimingEvent(
            backing_t=round(float(t_b), 3),
            vocal_t=round(float(o_v[k]), 3),
            lag_ms=round(1000.0 * float(o_v[k] - t_b), 1),
        ))

    lags = np.array([e.lag_ms for e in events], dtype=float)
    summary = {
        "backing_onsets": int(len(o_b)),
        "vocal_onsets":   int(len(o_v)),
        "matched":        int(len(events)),
        "unmatched_vocal": int(np.sum(~used)),
        "median_lag_ms":  round(float(np.median(lags)), 1) if lags.size else None,
        "mean_abs_lag_ms": round(float(np.mean(np.abs(lags))), 1) if lags.size else None,
        "bias":           ("dragging" if lags.size and np.median(lags) > 20 else
                           "rushing"  if lags.size and np.median(lags) < -20 else
                           "on-time") if lags.size else None,
    }
    return {"events": [asdict(e) for e in events], "summary": summary}


# ---------------------------------------------------------------- breath support

@dataclass
class BreathNote:
    start: float
    end: float
    note: str
    slope_db_per_s: float   # negative = fading
    drop_db: float          # total dB drop end vs start
    rating: str             # "supported" | "fading" | "collapsing"


def measure_breath_support(vocal: np.ndarray, sr: int, pt: PitchTrack) -> list[BreathNote]:
    """For each sustained note, fit a line to dB(RMS) over the note's duration.

    A well-supported note holds amplitude within ~3 dB. Notes that drop > 6 dB
    over their duration are losing support; > 12 dB is collapsing.
    """
    hop = 512
    # frame-wise RMS
    frame_len = 2048
    pad = vocal
    if len(pad) < frame_len:
        pad = np.pad(pad, (0, frame_len - len(pad)))
    rms_frames = []
    for start in range(0, len(pad) - frame_len + 1, hop):
        block = pad[start:start + frame_len]
        rms_frames.append(np.sqrt(np.mean(block * block) + 1e-12))
    rms_t = np.arange(len(rms_frames)) * (hop / sr)
    rms = np.array(rms_frames, dtype=float)
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-6))

    out: list[BreathNote] = []
    midi = hz_to_midi(pt.f0)
    for i, j in _segments_of_sustained_notes(pt, min_seconds=0.6):
        t0, t1 = float(pt.times[i]), float(pt.times[j - 1])
        # window the RMS frames inside this note
        sel = (rms_t >= t0) & (rms_t <= t1)
        if sel.sum() < 4:
            continue
        seg_t = rms_t[sel]
        seg_db = rms_db[sel]
        # robust line fit
        slope, intercept = np.polyfit(seg_t - seg_t[0], seg_db, 1)
        drop = float(seg_db[-1] - seg_db[0])

        if abs(drop) <= 3:
            rating = "supported"
        elif drop < -12:
            rating = "collapsing"
        elif drop < -6:
            rating = "fading"
        else:
            rating = "supported"

        out.append(BreathNote(
            start=round(t0, 3),
            end=round(t1, 3),
            note=midi_to_name(float(np.nanmedian(midi[i:j]))),
            slope_db_per_s=round(float(slope), 2),
            drop_db=round(drop, 1),
            rating=rating,
        ))
    return out


# ---------------------------------------------------------------- tone

def measure_tone(backing: np.ndarray, vocal: np.ndarray, sr: int) -> dict:
    """Median spectral centroid (brightness) and HNR (clarity) deltas vocal - backing."""
    import librosa

    def _centroid_db_hnr(y):
        S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
        cent = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
        # HNR via autocorrelation peak ratio per frame, voiced frames only
        pt = track_pitch(y, sr, engine="pyin")
        voiced = pt.voiced
        if voiced.sum() == 0:
            return float(np.median(cent)), float("nan")
        # Recompute HNR with a simple acf approach per frame
        hop = 512
        frame = 2048
        hnrs = []
        for k, v in enumerate(voiced):
            if not v:
                continue
            s = k * hop
            if s + frame > len(y):
                break
            seg = y[s:s + frame] - np.mean(y[s:s + frame])
            ac = np.correlate(seg, seg, mode="full")[len(seg) - 1:]
            if ac[0] <= 0:
                continue
            # peak in plausible f0 lag range
            lo, hi = int(sr / 1000), int(sr / 65)
            hi = min(hi, len(ac) - 1)
            if hi <= lo:
                continue
            peak = float(np.max(ac[lo:hi]))
            r = peak / ac[0]
            r = max(min(r, 0.999), 1e-6)
            hnrs.append(10.0 * np.log10(r / (1 - r)))
        med_hnr = float(np.median(hnrs)) if hnrs else float("nan")
        return float(np.median(cent)), med_hnr

    cb, hb = _centroid_db_hnr(backing)
    cv, hv = _centroid_db_hnr(vocal)
    delta_cent = cv - cb
    delta_hnr = hv - hb if not (np.isnan(hv) or np.isnan(hb)) else float("nan")

    notes = []
    if abs(delta_cent) > 300:
        direction = "brighter" if delta_cent > 0 else "darker"
        notes.append(f"Vocal is {direction} than backing by ~{abs(int(delta_cent))} Hz "
                     f"in spectral centroid. Try a more "
                     f"{'rounded vowel shape (less smile)' if delta_cent > 0 else 'open vowel shape (raise soft palate)'}.")
    if not np.isnan(delta_hnr) and delta_hnr < -3:
        notes.append(f"Vocal HNR is {abs(round(delta_hnr,1))} dB lower than backing — "
                     f"more breathy/noisy tone. Engage more cord closure (think 'm' "
                     f"resonance before the vowel).")

    return {
        "backing_centroid_hz": round(cb, 1),
        "vocal_centroid_hz":   round(cv, 1),
        "delta_centroid_hz":   round(delta_cent, 1),
        "backing_hnr_db":      None if np.isnan(hb) else round(hb, 1),
        "vocal_hnr_db":        None if np.isnan(hv) else round(hv, 1),
        "delta_hnr_db":        None if np.isnan(delta_hnr) else round(delta_hnr, 1),
        "notes": notes,
    }


# ---------------------------------------------------------------- public entry

def analyze_quality(
    backing_path: str,
    vocal_path: str,
    sr: int = 22050,
    engine: str = "pyin",
    out_json: str | None = None,
) -> dict:
    yb, sr = load_mono(backing_path, target_sr=sr)
    yv, _  = load_mono(vocal_path, target_sr=sr)
    pt_v = track_pitch(yv, sr, engine=engine)

    vib = measure_vibrato(pt_v)
    tim = measure_timing(yb, yv, sr)
    brt = measure_breath_support(yv, sr, pt_v)
    ton = measure_tone(yb, yv, sr)

    report = {
        "engine": engine,
        "vibrato_notes":  [asdict(v) for v in vib],
        "timing":         tim,
        "breath_notes":   [asdict(b) for b in brt],
        "tone":           ton,
    }
    if out_json:
        Path(out_json).write_text(json.dumps(report, indent=2))
    return report


def format_quality_report(r: dict) -> str:
    lines = ["=== Voice-quality report ==="]

    # vibrato
    lines.append("")
    lines.append(f"-- Vibrato ({len(r['vibrato_notes'])} sustained notes) --")
    if not r["vibrato_notes"]:
        lines.append("  (no sustained notes detected)")
    for v in r["vibrato_notes"][:20]:
        lines.append(f"  [{v['start']:>6.2f}s – {v['end']:>6.2f}s] {v['note']:<4} "
                     f"rate {v['rate_hz']:>4.1f} Hz   depth {v['depth_cents']:>5.1f}¢   {v['rating']}")
    if len(r["vibrato_notes"]) > 20:
        lines.append(f"  ... ({len(r['vibrato_notes']) - 20} more)")

    # timing
    s = r["timing"]["summary"]
    lines.append("")
    lines.append("-- Timing --")
    lines.append(f"  Onsets: backing={s['backing_onsets']}  vocal={s['vocal_onsets']}  matched={s['matched']}")
    if s.get("median_lag_ms") is not None:
        lines.append(f"  Median lag: {s['median_lag_ms']:+.1f} ms   "
                     f"mean |lag|: {s['mean_abs_lag_ms']:.1f} ms   "
                     f"bias: {s['bias']}")

    # breath
    lines.append("")
    lines.append(f"-- Breath support ({len(r['breath_notes'])} long notes) --")
    if not r["breath_notes"]:
        lines.append("  (no notes >= 0.6 s)")
    for b in r["breath_notes"][:20]:
        lines.append(f"  [{b['start']:>6.2f}s – {b['end']:>6.2f}s] {b['note']:<4} "
                     f"slope {b['slope_db_per_s']:+5.2f} dB/s   drop {b['drop_db']:+5.1f} dB   {b['rating']}")

    # tone
    t = r["tone"]
    lines.append("")
    lines.append("-- Tone --")
    lines.append(f"  Centroid: backing={t['backing_centroid_hz']} Hz   vocal={t['vocal_centroid_hz']} Hz   "
                 f"Δ {t['delta_centroid_hz']:+.1f} Hz")
    if t["delta_hnr_db"] is not None:
        lines.append(f"  HNR:      backing={t['backing_hnr_db']} dB    vocal={t['vocal_hnr_db']} dB    "
                     f"Δ {t['delta_hnr_db']:+.1f} dB")
    for n in t["notes"]:
        lines.append(f"  → {n}")

    return "\n".join(lines)
