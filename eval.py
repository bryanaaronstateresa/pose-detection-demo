"""
Accuracy eval harness: run the detector over labeled clips and score it.

Turns threshold tuning (KP_CONF, *_BH margins, TOUCH_MIN, CONCEAL_DWELL) into a
measured loop instead of eyeballing: label once, tweak a knob, re-run, compare.

Usage:
    python eval.py --labels labels.csv [--clips DIR] [--preset 2] [--max-frames N]

labels.csv format (header required), one row per EXPECTED flag window:
    clip,start_s,end_s,expected,zone
    theft1.mp4,4.0,9.5,any,
    theft1.mp4,14.0,18.0,CONCEAL,
    browsing.mp4,,,,            <- clip listed with no window = must stay silent
    aisle.mp4,3.0,7.0,any,120:80:520:400   <- optional shelf zone x1:y1:x2:y2

- `expected` is CONCEAL / HIGH / MEDIUM, or `any` to accept any of the three.
- `zone` (optional) sets the shelf zone for that clip; blank = whole frame.
  One zone per clip is enough for eval; the first non-blank value wins.
- WATCH events are reported but never scored (they're behavioral hints).

Scoring per clip:
    hit    = a labeled window containing >= 1 matching flag
    miss   = a labeled window with none
    FP     = a flag outside every labeled window
    precision = in-window flags / all flags ; recall = hits / windows
"""
import argparse
import csv
import datetime
import os
from collections import defaultdict

import cv2

import core
from core import PoseDetector

SCORED_LEVELS = ("CONCEAL", "HIGH", "MEDIUM")

# knobs recorded in every report so a pasted result is self-describing --
# without these you can't tell WHICH configuration produced WHICH numbers.
REPORT_KNOBS = ("KP_CONF", "SMOOTH_ALPHA", "TOUCH_MIN", "CONCEAL_DWELL",
                "CONCEAL_WINDOW", "FLAG_COOLDOWN", "SHELF_MARGIN_BH",
                "TORSO_MARGIN_BH", "HELD_MARGIN_BH", "BAG_MARGIN_BH")


def config_header(args):
    import torch
    import ultralytics
    dev = "cuda" if core.DEVICE == 0 else core.DEVICE
    lines = [
        f"eval run {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
        f"device={dev} fp16={core.QUANT or 'off'} preset={args.preset} "
        f"torch={torch.__version__} ultralytics={ultralytics.__version__}",
        "knobs: " + " ".join(f"{k}={getattr(core, k)}" for k in REPORT_KNOBS),
    ]
    return lines


def load_labels(path):
    """-> {clip: {"windows": [(start, end, expected)], "zone": [box] or None}}"""
    clips = defaultdict(lambda: {"windows": [], "zone": None})
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            clip = (row.get("clip") or "").strip()
            if not clip:
                continue
            entry = clips[clip]
            zone = (row.get("zone") or "").strip()
            if zone and entry["zone"] is None:
                entry["zone"] = [tuple(int(v) for v in zone.split(":"))]
            start, end = (row.get("start_s") or "").strip(), \
                         (row.get("end_s") or "").strip()
            if start and end:
                exp = ((row.get("expected") or "any").strip().upper() or "ANY")
                entry["windows"].append((float(start), float(end), exp))
    return dict(clips)


def eval_clip(path, windows, zone, preset, max_frames):
    """Run the detector headless; map each flag to video time via frame index."""
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not src_fps or src_fps <= 0 or src_fps > 120:
        src_fps = 30.0

    first = cv2.VideoCapture(path)
    ok, frame0 = first.read()
    first.release()
    if not ok:
        return None
    h, w = frame0.shape[:2]
    zones = zone if zone else [(0, 0, w, h)]

    det = PoseDetector(preset_key=preset, use_bags=True, shelf_zones=zones,
                       snapshot_dir="eval_flags")
    n_seen = 0
    flags = []            # (video_t, level, detail)
    watch = 0
    n_frames = 0
    for _frame in det.run(path):
        n_frames += 1
        # attribute any newly emitted events to this frame's video time
        for ev in det.events[n_seen:]:
            if ev["level"] in SCORED_LEVELS:
                flags.append((n_frames / src_fps, ev["level"], ev["detail"]))
            else:
                watch += 1
        n_seen = len(det.events)
        if max_frames and n_frames >= max_frames:
            break

    hits, misses = 0, 0
    matched = set()
    for start, end, exp in windows:
        found = [i for i, (t, lvl, _d) in enumerate(flags)
                 if start <= t <= end and (exp == "ANY" or lvl == exp)]
        if found:
            hits += 1
            matched.update(found)
        else:
            misses += 1
    # any flag inside ANY window (regardless of expected level) isn't an FP
    in_any_window = {i for i, (t, _l, _d) in enumerate(flags)
                     if any(s <= t <= e for s, e, _x in windows)}
    fps_events = [flags[i] for i in range(len(flags)) if i not in in_any_window]

    return {"frames": n_frames, "flags": flags, "watch": watch,
            "hits": hits, "misses": misses, "false_pos": fps_events,
            "proc_fps": det.stats["fps"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--labels", default="labels.csv")
    ap.add_argument("--clips", default=".", help="directory containing the clips")
    ap.add_argument("--preset", default="2", help="quality preset key")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="cap frames per clip (0 = whole clip)")
    args = ap.parse_args()

    labels = load_labels(args.labels)
    if not labels:
        print(f"No rows found in {args.labels}")
        return

    report = config_header(args)

    def emit(line=""):
        print(line)
        report.append(line)

    for line in report:
        print(line)

    tot_hits = tot_windows = tot_flags = tot_inwin = 0
    for clip, info in labels.items():
        path = clip if os.path.isabs(clip) else os.path.join(args.clips, clip)
        if not os.path.exists(path):
            emit(f"\n{clip}: MISSING FILE ({path})")
            continue
        r = eval_clip(path, info["windows"], info["zone"],
                      args.preset, args.max_frames)
        if r is None:
            emit(f"\n{clip}: could not open")
            continue
        nwin, nflag = len(info["windows"]), len(r["flags"])
        inwin = nflag - len(r["false_pos"])
        tot_hits += r["hits"]
        tot_windows += nwin
        tot_flags += nflag
        tot_inwin += inwin
        emit(f"\n{clip}  ({r['frames']} frames @ {r['proc_fps']:.1f} proc-fps)")
        emit(f"  windows: {nwin}  hits: {r['hits']}  misses: {r['misses']}")
        emit(f"  flags: {nflag}  in-window: {inwin}  "
             f"false-positives: {len(r['false_pos'])}  (watch: {r['watch']})")
        for t, lvl, det_ in r["false_pos"]:
            emit(f"    FP @ {t:6.1f}s  {lvl:<8} {det_}")

    emit("\n" + "=" * 52)
    prec = tot_inwin / tot_flags if tot_flags else 1.0
    rec = tot_hits / tot_windows if tot_windows else 1.0
    emit(f"TOTAL  precision: {prec:.2f}  ({tot_inwin}/{tot_flags} flags in-window)")
    emit(f"       recall:    {rec:.2f}  ({tot_hits}/{tot_windows} windows hit)")

    # save the full report so results survive the terminal and can be shared
    os.makedirs("eval_runs", exist_ok=True)
    out = os.path.join(
        "eval_runs", f"eval_{datetime.datetime.now():%Y%m%d_%H%M%S}.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print(f"\nReport saved to {out}  <- copy/paste this file to share results")


if __name__ == "__main__":
    main()
