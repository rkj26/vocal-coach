"""Offline analyzer: backing vs your vocal -> timestamped report of off-pitch regions."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from .pitch import (
    PitchTrack, track_pitch, hz_to_midi, midi_to_hz, midi_to_name, cents_off,
)


@dataclass
class Issue:
    start: float
    end: float
    target_note: str
    sung_note: str
    median_cents_off: float
    octave_diff: int      # signed octaves: sung minus target (0 = same octave)
    direction: str        # "flat" | "sharp"
    severity: str         # "minor" | "major" | "wrong-note" | "octave"
    suggestion: str


# ---------- IO ----------

def load_mono(path: str | Path, target_sr: int = 22050) -> tuple[np.ndarray, int]:
    import librosa
    y, sr = librosa.load(str(path), sr=target_sr, mono=True)
    return y.astype(np.float32), sr


# ---------- alignment ----------

def align_dtw(vocal: np.ndarray, backing: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Return time-warped (vocal_times_in_backing_frame, backing_times) mapping.
    For most use cases, prefer pre-aligning in a DAW and pass align=False upstream.
    """
    import librosa
    hop = 512
    cv = librosa.feature.chroma_cqt(y=vocal, sr=sr, hop_length=hop)
    cb = librosa.feature.chroma_cqt(y=backing, sr=sr, hop_length=hop)
    D, wp = librosa.sequence.dtw(X=cv, Y=cb, metric="cosine")
    wp = wp[::-1]  # earliest first
    vocal_t = wp[:, 0] * hop / sr
    back_t  = wp[:, 1] * hop / sr
    return vocal_t, back_t


def warp_vocal_pitch(vp: PitchTrack, vocal_t: np.ndarray, back_t: np.ndarray) -> PitchTrack:
    """Resample vocal pitch onto backing's timeline using the DTW path.

    The DTW path can map several backing frames to the same vocal frame (and
    vice versa), producing duplicate back_t values. np.interp requires xp to be
    monotonically increasing, so we keep the first occurrence of each back_t.
    """
    keep = np.concatenate(([True], np.diff(back_t) > 0))
    bt = back_t[keep]
    vt = vocal_t[keep]
    finite = ~np.isnan(vp.f0)
    if not np.any(finite):
        new_f0 = np.full_like(bt, np.nan, dtype=float)
        return PitchTrack(times=bt, f0=new_f0, voiced=np.zeros_like(bt, dtype=bool),
                          sr=vp.sr, hop=vp.hop)
    f0_at_vt = np.interp(vt, vp.times[finite], vp.f0[finite])
    out_of_range = (vt < vp.times[finite][0]) | (vt > vp.times[finite][-1])
    f0_at_vt[out_of_range] = np.nan
    return PitchTrack(times=bt, f0=f0_at_vt, voiced=~np.isnan(f0_at_vt),
                      sr=vp.sr, hop=vp.hop)


# ---------- comparison ----------

def compare_tracks(
    vocal_pt: PitchTrack,
    backing_pt: PitchTrack,
    cents_tolerance: float = 50.0,
    min_region_seconds: float = 0.20,
) -> list[Issue]:
    """Walk frame-by-frame; group consecutive off-pitch frames into Issues."""
    # interpolate vocal onto backing's grid if grids differ.
    # np.interp clamps outside [xp[0], xp[-1]] — mask those regions out so we
    # don't invent off-pitch issues before the vocal starts or after it ends.
    if not np.array_equal(vocal_pt.times, backing_pt.times):
        finite_v = ~np.isnan(vocal_pt.f0)
        if not np.any(finite_v):
            return []
        xp = vocal_pt.times[finite_v]
        fp = vocal_pt.f0[finite_v]
        f0_v = np.interp(backing_pt.times, xp, fp)
        out_of_range = (backing_pt.times < xp[0]) | (backing_pt.times > xp[-1])
        f0_v[out_of_range] = np.nan
    else:
        f0_v = vocal_pt.f0

    f0_b = backing_pt.f0
    times = backing_pt.times

    raw_cents = np.full_like(f0_v, np.nan, dtype=float)
    mask = (~np.isnan(f0_v)) & (~np.isnan(f0_b))
    raw_cents[mask] = 1200.0 * np.log2(f0_v[mask] / f0_b[mask])

    # Separate octave offset from in-octave error. A singer who can't reach
    # the original's range still hits the right pitch class — that's an octave
    # issue, not a wrong-note. Round to the nearest octave; the remainder is
    # the true in-tune/out-of-tune signal.
    octave_diff = np.where(mask, np.round(raw_cents / 1200.0), 0).astype(int)
    cents = np.where(mask, raw_cents - 1200.0 * octave_diff, np.nan)

    off = (np.abs(cents) > cents_tolerance) | (octave_diff != 0)
    off &= ~np.isnan(raw_cents)

    issues: list[Issue] = []
    i = 0
    n = len(off)
    while i < n:
        if not off[i]:
            i += 1
            continue
        j = i
        while j < n and off[j]:
            j += 1
        t0, t1 = times[i], times[j - 1]
        if (t1 - t0) >= min_region_seconds:
            seg_cents = cents[i:j]
            seg_octave = octave_diff[i:j]
            seg_target = f0_b[i:j]
            seg_sung = f0_v[i:j]
            med = float(np.nanmedian(seg_cents))
            # Use the mode octave_diff over the segment (most-common integer).
            unique, counts = np.unique(seg_octave, return_counts=True)
            oct_med = int(unique[np.argmax(counts)])
            target_med = float(np.nanmedian(seg_target))
            sung_med = float(np.nanmedian(seg_sung))
            tgt_note = midi_to_name(hz_to_midi(target_med))
            sung_note = midi_to_name(hz_to_midi(sung_med))
            direction = "sharp" if med > 0 else "flat"
            if oct_med != 0 and abs(med) <= cents_tolerance:
                sev = "octave"
            elif abs(med) > 200:
                sev = "wrong-note"
            elif abs(med) > 100:
                sev = "major"
            else:
                sev = "minor"
            issues.append(Issue(
                start=round(float(t0), 3),
                end=round(float(t1), 3),
                target_note=tgt_note,
                sung_note=sung_note,
                median_cents_off=round(med, 1),
                octave_diff=oct_med,
                direction=direction,
                severity=sev,
                suggestion=_suggest(sev, direction, tgt_note, sung_note, med, t1 - t0, oct_med),
            ))
        i = j
    return issues


def _suggest(sev: str, direction: str, target: str, sung: str, cents: float, dur: float, octave_diff: int = 0) -> str:
    if sev == "octave":
        n_oct = abs(octave_diff)
        where = "below" if octave_diff < 0 else "above"
        plural = "s" if n_oct > 1 else ""
        return (f"Right note, wrong octave — you sang {sung} ({n_oct} octave{plural} {where} "
                f"the target {target}). If the original range is out of reach, transpose the "
                f"backing or commit to singing the whole phrase in your octave.")
    if sev == "wrong-note":
        return (f"Wrong note — you sang ~{sung} instead of {target}. "
                f"Practice this interval slowly with a piano or drone on {target}.")
    if sev == "major":
        verb = "drag down" if direction == "sharp" else "scoop up to"
        return (f"~{abs(int(cents))}¢ {direction}. You're consistently {direction} of {target}. "
                f"Try sustaining {target} on a drone for 10s before this phrase; "
                f"{verb} the pitch from where you land.")
    # minor
    if dur > 1.0:
        return (f"Slightly {direction} (~{abs(int(cents))}¢) on a long note — common when breath "
                f"support fades. Reset breath before {target} and aim a hair "
                f"{'lower' if direction=='sharp' else 'higher'} mentally.")
    return (f"Slightly {direction} (~{abs(int(cents))}¢) — a brief glide. "
            f"Land on {target} more decisively rather than approaching "
            f"from {'above' if direction == 'sharp' else 'below'}.")


# ---------- public entry ----------

def analyze(
    backing_path: str,
    vocal_path: str,
    key: str | None = None,           # currently informational; kept for future scale-fallback mode
    sr: int = 22050,
    align: bool = False,
    engine: str = "pyin",
    cents_tolerance: float = 50.0,
    out_json: str | None = None,
) -> dict:
    yb, sr = load_mono(backing_path, target_sr=sr)
    yv, _  = load_mono(vocal_path, target_sr=sr)

    pt_b = track_pitch(yb, sr, engine=engine)
    pt_v = track_pitch(yv, sr, engine=engine)

    if align:
        v_t, b_t = align_dtw(yv, yb, sr)
        pt_v = warp_vocal_pitch(pt_v, v_t, b_t)

    issues = compare_tracks(pt_v, pt_b, cents_tolerance=cents_tolerance)

    voiced_overlap = float(np.mean(
        (~np.isnan(pt_v.f0[:len(pt_b.f0)])) & (~np.isnan(pt_b.f0[:len(pt_v.f0)]))
    )) if len(pt_v.f0) and len(pt_b.f0) else 0.0

    report = {
        "key": key,
        "engine": engine,
        "aligned": align,
        "cents_tolerance": cents_tolerance,
        "voiced_overlap_fraction": round(voiced_overlap, 3),
        "issue_count": len(issues),
        "issues": [asdict(i) for i in issues],
    }
    if out_json:
        Path(out_json).write_text(json.dumps(report, indent=2))
    return report


def format_report(report: dict) -> str:
    lines = []
    lines.append(f"Engine: {report['engine']}  Aligned: {report['aligned']}  "
                 f"Tolerance: ±{report['cents_tolerance']}¢")
    n_oct = sum(1 for i in report["issues"] if i["severity"] == "octave")
    n_wrong = sum(1 for i in report["issues"] if i["severity"] == "wrong-note")
    n_major = sum(1 for i in report["issues"] if i["severity"] == "major")
    n_minor = sum(1 for i in report["issues"] if i["severity"] == "minor")
    lines.append(f"Voiced-overlap: {report['voiced_overlap_fraction']*100:.1f}%   "
                 f"Issues: {report['issue_count']}  "
                 f"(octave={n_oct}, wrong-note={n_wrong}, major={n_major}, minor={n_minor})")
    if report.get("key"):
        lines.append(f"Key: {report['key']}")
    lines.append("-" * 72)
    for i in report["issues"]:
        oct_tag = ""
        if i.get("octave_diff"):
            oct_tag = f" oct{i['octave_diff']:+d}"
        lines.append(
            f"[{i['start']:>6.2f}s – {i['end']:>6.2f}s] "
            f"{i['severity']:<10} target {i['target_note']:<4} "
            f"sung {i['sung_note']:<4}{oct_tag} "
            f"{i['median_cents_off']:+6.1f}¢ ({i['direction']})\n"
            f"        → {i['suggestion']}"
        )
    if not report["issues"]:
        lines.append("No off-pitch regions detected above the tolerance. Nice.")
    return "\n".join(lines)
