"""Render a multi-panel pitch + envelope + timing graph for offline review.

Run via:
    python -m vocal_coach plot --backing back.wav --vocal me.wav [--out plot.png]

The output is three stacked panels sharing a time axis:
  1. Pitch contour (backing vs vocal), with off-pitch regions shaded by severity.
  2. RMS envelope of the vocal in dB — flat/decaying regions reveal breath issues.
  3. Onset markers (backing vs vocal), with matched onset lag shown in ms.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .analyzer import load_mono, align_dtw, warp_vocal_pitch, compare_tracks
from .pitch import track_pitch, hz_to_midi, midi_to_name


_SEVERITY_COLOR = {
    "octave":     "#9b59b6",
    "wrong-note": "#e74c3c",
    "major":      "#e67e22",
    "minor":      "#f1c40f",
}


def render_pitch_plot(
    backing_path: str,
    vocal_path: str,
    out_path: str | None = None,
    sr: int = 22050,
    engine: str = "pyin",
    align: bool = False,
    cents_tolerance: float = 50.0,
) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import librosa

    yb, sr = load_mono(backing_path, target_sr=sr)
    yv, _ = load_mono(vocal_path, target_sr=sr)
    pt_b = track_pitch(yb, sr, engine=engine)
    pt_v = track_pitch(yv, sr, engine=engine)
    if align:
        v_t, b_t = align_dtw(yv, yb, sr)
        pt_v = warp_vocal_pitch(pt_v, v_t, b_t)

    issues = compare_tracks(pt_v, pt_b, cents_tolerance=cents_tolerance)

    midi_b = hz_to_midi(pt_b.f0)
    midi_v = hz_to_midi(pt_v.f0)
    finite = np.concatenate([midi_b[~np.isnan(midi_b)], midi_v[~np.isnan(midi_v)]])
    if finite.size == 0:
        raise RuntimeError("No voiced frames detected in either file.")
    lo, hi = int(np.floor(finite.min())) - 1, int(np.ceil(finite.max())) + 1

    # vocal RMS envelope in dB
    hop = 512
    frame = 2048
    rms = librosa.feature.rms(y=yv, frame_length=frame, hop_length=hop)[0]
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-6))
    rms_t = np.arange(len(rms_db)) * (hop / sr)

    # onsets
    o_b = librosa.onset.onset_detect(y=yb, sr=sr, units="time", backtrack=True)
    o_v = librosa.onset.onset_detect(y=yv, sr=sr, units="time", backtrack=True)

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(14, 9),
        gridspec_kw={"height_ratios": [4, 1.5, 1.5]},
        sharex=True,
    )

    # ---- panel 1: pitch ----
    for i in issues:
        ax1.axvspan(i.start, i.end,
                    color=_SEVERITY_COLOR.get(i.severity, "#cccccc"),
                    alpha=0.15, linewidth=0)
    ax1.plot(pt_b.times, midi_b, label="backing", color="#2980b9", linewidth=1.6)
    ax1.plot(pt_v.times, midi_v, label="vocal",   color="#27ae60", linewidth=1.2, alpha=0.9)
    ax1.set_ylim(lo, hi)
    yticks = list(range(lo, hi + 1))
    ax1.set_yticks(yticks)
    ax1.set_yticklabels([midi_to_name(float(m)) for m in yticks], fontsize=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)
    ax1.set_ylabel("note")
    ax1.set_title(f"Pitch + envelope + timing: {Path(backing_path).name} vs {Path(vocal_path).name}")
    ax1.legend(loc="upper right")

    # ---- panel 2: vocal RMS in dB ----
    ax2.fill_between(rms_t, rms_db, np.min(rms_db), color="#27ae60", alpha=0.35, linewidth=0)
    ax2.plot(rms_t, rms_db, color="#27ae60", linewidth=0.9)
    ax2.set_ylabel("vocal\nRMS (dB)")
    ax2.grid(linestyle=":", alpha=0.4)

    # ---- panel 3: onsets + matched lag ----
    # baseline tracks
    ax3.set_ylim(-0.6, 1.6)
    ax3.set_yticks([0, 1])
    ax3.set_yticklabels(["vocal", "backing"], fontsize=9)
    ax3.vlines(o_b, 0.7, 1.3, color="#2980b9", linewidth=1.2)
    ax3.vlines(o_v, -0.3, 0.3, color="#27ae60", linewidth=1.2)
    # greedy match within ±250 ms, draw lag arrows
    win = 0.25
    used = np.zeros(len(o_v), dtype=bool)
    lags_ms: list[float] = []
    for t_b in o_b:
        if len(o_v) == 0:
            break
        diffs = o_v - t_b
        cand_mask = (~used) & (np.abs(diffs) <= win)
        if not np.any(cand_mask):
            continue
        cand_idx = np.where(cand_mask)[0]
        k = cand_idx[np.argmin(np.abs(diffs[cand_idx]))]
        used[k] = True
        lag = float(o_v[k] - t_b)
        lags_ms.append(lag * 1000.0)
        ax3.plot([t_b, o_v[k]], [1, 0],
                 color=("#c0392b" if lag > 0 else "#16a085"),
                 linewidth=0.5, alpha=0.5)
    ax3.grid(axis="x", linestyle=":", alpha=0.4)
    ax3.set_xlabel("time (s)")
    if lags_ms:
        med = float(np.median(lags_ms))
        bias = "dragging" if med > 20 else ("rushing" if med < -20 else "on-time")
        ax3.text(0.01, 0.97,
                 f"matched {len(lags_ms)} onsets   median lag {med:+.0f} ms   ({bias})",
                 transform=ax3.transAxes, va="top", ha="left",
                 fontsize=8, color="#333333")

    out = out_path or str(Path(vocal_path).with_suffix(".pitch.png"))
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out
