"""Singing-coach CLI.

Usage:
  python -m singing_coach analyze   --backing back.wav --vocal me.wav [--key Dmaj] [--align]
  python -m singing_coach tuner     [--key Dmaj]
  python -m singing_coach tune-rec  --recording scales.wav [--key Dmaj]
  python -m singing_coach live      --backing back.wav [--key Dmaj]

Common opts: --engine {pyin,crepe}  --sr 22050  --tolerance 50
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="singing_coach")
    sub = p.add_subparsers(dest="cmd", required=True)

    # ---- analyze ----
    a = sub.add_parser("analyze", help="Compare your vocal recording to the backing vocal")
    a.add_argument("--backing", required=True)
    a.add_argument("--vocal", required=True)
    a.add_argument("--key", default=None, help="e.g. Dmaj, F#min (optional)")
    a.add_argument("--sr", type=int, default=22050)
    a.add_argument("--engine", choices=["pyin", "crepe"], default="pyin")
    a.add_argument("--align", action="store_true",
                   help="Run DTW alignment (use only if not pre-aligned in a DAW)")
    a.add_argument("--tolerance", type=float, default=50.0, help="Cents")
    a.add_argument("--json", dest="out_json", default=None,
                   help="Also write the report as JSON to this path")

    # ---- tuner ----
    t = sub.add_parser("tuner", help="Live mic tuner")
    t.add_argument("--key", default=None, help="Snap target to this key's scale")
    t.add_argument("--sr", type=int, default=22050)
    t.add_argument("--block-ms", type=float, default=46.0)
    t.add_argument("--device", default=None,
                   help="Input device index or substring (use --list-devices)")
    t.add_argument("--list-devices", action="store_true")

    # ---- tune-rec ----
    tr = sub.add_parser("tune-rec", help="Analyze a recording of tuning exercises")
    tr.add_argument("--recording", required=True)
    tr.add_argument("--key", default=None)
    tr.add_argument("--sr", type=int, default=22050)
    tr.add_argument("--engine", choices=["pyin", "crepe"], default="pyin")
    tr.add_argument("--tolerance", type=float, default=25.0)
    tr.add_argument("--json", dest="out_json", default=None)

    # ---- live ----
    lv = sub.add_parser("live", help="Real-time backing playback + mic comparison")
    lv.add_argument("--backing", required=True)
    lv.add_argument("--sr", type=int, default=22050)
    lv.add_argument("--blocksize", type=int, default=1024,
                    help="Smaller = lower latency but noisier pitch (min ~512)")
    lv.add_argument("--tolerance", type=float, default=50.0)
    lv.add_argument("--input-device", default=None)
    lv.add_argument("--output-device", default=None)
    lv.add_argument("--mic-gain", type=float, default=1.0)
    lv.add_argument("--list-devices", action="store_true")

    args = p.parse_args(argv)

    if args.cmd in ("tuner", "live") and getattr(args, "list_devices", False):
        import sounddevice as sd
        print(sd.query_devices())
        return 0

    if args.cmd == "analyze":
        from .analyzer import analyze, format_report
        report = analyze(
            backing_path=args.backing, vocal_path=args.vocal, key=args.key,
            sr=args.sr, align=args.align, engine=args.engine,
            cents_tolerance=args.tolerance, out_json=args.out_json,
        )
        print(format_report(report))
        return 0

    if args.cmd == "tuner":
        from .tuner import run_tuner
        run_tuner(sr=args.sr, block_ms=args.block_ms, key=args.key,
                  device=_coerce_device(args.device))
        return 0

    if args.cmd == "tune-rec":
        from .tuner import analyze_tuning_recording, format_tuning_report
        report = analyze_tuning_recording(
            path=args.recording, key=args.key, sr=args.sr,
            cents_tolerance=args.tolerance, engine=args.engine,
        )
        if args.out_json:
            from pathlib import Path
            Path(args.out_json).write_text(json.dumps(report, indent=2))
        print(format_tuning_report(report))
        return 0

    if args.cmd == "live":
        from .live import run_live
        run_live(
            backing_path=args.backing, sr=args.sr, blocksize=args.blocksize,
            cents_tolerance=args.tolerance,
            input_device=_coerce_device(args.input_device),
            output_device=_coerce_device(args.output_device),
            mic_gain=args.mic_gain,
        )
        return 0

    p.error(f"Unknown command {args.cmd}")
    return 2


def _coerce_device(d):
    """sounddevice accepts int index or str substring; CLI gives us str only."""
    if d is None:
        return None
    try:
        return int(d)
    except (ValueError, TypeError):
        return d


if __name__ == "__main__":
    sys.exit(main())
