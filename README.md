# vocal-coach

Pitch-aware feedback on your singing — offline analyzer, live mic tuner, and live backing-track playback. Compares your vocal against a reference, flags off-pitch regions with per-region practice suggestions, and can render a pitch graph so you can *see* what your voice did.

---

## Install

```bash
git clone https://github.com/rkj26/vocal-coach.git
cd vocal-coach
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

CREPE (`--engine crepe`) is optional and pulls in TensorFlow. The default `pyin` engine works fine.

---

## Commands

All commands run as `python -m vocal_coach <cmd> ...` from the repo root.

### `analyze` — compare your vocal to the reference (offline)

```bash
python -m vocal_coach analyze --backing back.wav --vocal me.wav --key Dmaj
# add --align if the two files aren't pre-aligned in a DAW
```

Outputs timestamped off-pitch regions with severity (`minor` / `major` / `wrong-note` / `octave`), direction, and a per-region practice suggestion. Octave errors are reported separately from genuine wrong notes — a singer who hits the right pitch class but a different octave (e.g. backing in head voice, you in chest voice) is flagged as `octave`, not `wrong-note`.

Add `--json out.json` to also dump the structured report.

### `plot` — render pitch + envelope + timing graph (offline)

```bash
python -m vocal_coach plot --backing back.wav --vocal me.wav --align --out plot.png
```

Renders three stacked panels sharing a time axis:

1. **Pitch** — backing (blue) and vocal (green) contours on a note-name y-axis, with each `analyze` issue shaded by severity colour.
2. **Vocal RMS envelope** in dB — flat or rapidly-decaying regions reveal breath issues.
3. **Onsets** for backing and vocal, with matched onsets connected by lag arrows (red = late, green = early) and a median-lag annotation.

Output defaults to `<vocal>.pitch.png`. Often more useful than reading the issue list — transitions, slides, envelope drops, and timing drag are all visible at a glance.

### `quality` — voice-quality report (offline)

```bash
python -m vocal_coach quality --backing back.wav --vocal me.wav
```

Things `analyze` can't see, computed by classical DSP:

- **Vibrato** — per sustained note: rate (Hz) and depth (cents), rated `none` / `shallow` / `good` / `wobble`.
- **Timing** — onset detection on both tracks, per-onset lag in ms, aggregate `dragging` / `rushing` / `on-time` bias.
- **Breath support** — per long note (≥0.6 s): linear fit of RMS-dB over the note. `supported` / `fading` / `collapsing`.
- **Tone** — median spectral centroid (brightness) and harmonic-to-noise ratio (clarity), reported as vocal-minus-backing deltas with specific suggestions when the gap is large.

Add `--json out.json` to also dump the structured report.

### `tuner` — live mic tuner

```bash
python -m vocal_coach tuner --key Dmaj
python -m vocal_coach tuner --list-devices    # find your mic
```

~46 ms blocks, autocorrelation pitch, optional key snap. Ctrl-C to stop.

### `tune-rec` — score a tuning-exercise recording (offline)

```bash
python -m vocal_coach tune-rec --recording scales.wav --key Dmaj
```

Per-note median cents-off plus a stability number (std-dev of cents while holding the note).

### `live` — backing track + real-time mic feedback

```bash
python -m vocal_coach live --backing back.wav --tolerance 50
```

Plays the backing through your output device while listening on the mic. Per-block (~46 ms) verdict in real time, then a session summary on exit. **Use headphones** — otherwise the backing leaks into the mic and the tracker locks onto the backing instead of you.

---

## Pre-aligning the vocal (recommended for `analyze` / `plot`)

DTW alignment (`--align`) works but is a major source of false off-pitch reports on repeated phrases or sparse vocal sections. Better:

1. Drop the backing on track 1 of your DAW.
2. Record (or import) your vocal on track 2, snapped to the same start.
3. Export each as a separate WAV at the same length and sample rate.
4. Run without `--align`.

---

## Notes on accuracy and latency

- Default sample rate is 22.05 kHz — plenty for vocal range and roughly 4× faster than 44.1 kHz.
- Offline pitch tracking uses `librosa.pyin` (probabilistic YIN), voiced/unvoiced-aware, handles reverb tails decently. Switch to `--engine crepe` if pyin is missing notes on a specific track.
- Live modes use a single autocorrelation per block instead of pyin/CREPE — that's what makes them low-latency, at the cost of slightly noisier per-frame estimates (mitigated by the 50-cent default tolerance).
- Mouth-to-feedback latency in `live` is roughly `2 × blocksize / sr`. At blocksize 1024, sr 22050, that's ~93 ms before any audio-driver overhead.

---

## Project layout

```
vocal-coach/                # repo root
├── vocal_coach/            # python package — run as `python -m vocal_coach`
│   ├── __init__.py
│   ├── __main__.py         # CLI dispatch
│   ├── pitch.py            # shared: f0 tracking, key/scale, midi <-> hz/name
│   ├── analyzer.py         # offline backing-vs-vocal pitch report
│   ├── quality.py          # offline vibrato / timing / breath / tone DSP
│   ├── plot.py             # offline pitch + envelope + timing graphs
│   ├── tuner.py            # live tuner + tuning-recording analyzer
│   └── live.py             # real-time backing + mic comparison
├── requirements.txt
└── README.md
```

---

## What this tool is and isn't

A useful supplementary practice tool, not a replacement for occasional lessons. It catches:

- **Tuning drift on sustained notes** (`analyze`) — consistent sharp/flat tendencies you can train out.
- **Octave / range issues** (`analyze`) — flagged separately so you don't conflate "can't reach the note" with "sang the wrong note".
- **Vibrato shape, timing drag, breath support, brightness/clarity** (`quality`) — coach-style feedback derived from classical DSP, no ML models required.
- **Visual transitions** (`plot`) — three-panel graph makes scoops, overshoots, slides, envelope drops, and timing drag obvious.

What it still can't do well:
- Categorical tone descriptions ("nasal", "pressed", "throaty") — those genuinely need a model trained on labelled vocal data, deliberately not included to keep install lightweight.
- Lyric intelligibility, vowel modification, register transitions — all on the wishlist.
