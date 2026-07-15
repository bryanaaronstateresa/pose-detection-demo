# Pose Detection Demo

Pose + tracking + bag detection + heuristic concealment rules. Real-time, no training data.

**This is a decision-support tool, not an autonomous theft detector.** It surfaces
activity near merchandise as **cues for a human to review** — flags are not proof
of theft. Because it reasons from body pose alone, it cannot see whether an item
actually transferred, so expect false positives during normal browsing (a hand
resting near the waist looks like a hand tucking something in). Treat the output
as a triaged review queue, not a verdict.

**Pipeline:** YOLO26-Pose (keypoints) → ByteTrack (per-person ID) →
YOLO26 (bag/backpack detection) → geometric "reach-then-conceal" rule →
scored review flag + snapshot.

## Quick start (Windows)

**Web UI (recommended):** double-click **`web.bat`**. A browser tab opens where
you pick quality, upload a video *or* use the webcam, draw shelf zones with the
mouse, and watch the live annotated stream.

**Terminal version:** double-click **`run.bat`** (or `run.bat sample.mp4`).

First run of either installs everything; later runs just launch.

**Linux / macOS:** run `./web.sh` for the UI or `./run.sh sample.mp4` for the
terminal version. Same auto-setup; the script installs the right PyTorch build
for the OS (macOS gets Apple-Silicon **MPS** GPU support automatically). If you
get "permission denied", run `chmod +x web.sh run.sh` once.

The device is auto-selected: **CUDA** (NVIDIA) → **MPS** (Apple Silicon) → **CPU**.

## Files

- `app.py` — web UI (Flask). Run with `web.bat` or `python app.py`.
- `detect.py` — terminal runner. Run with `run.bat` or `python detect.py <src>`.
- `core.py` — shared detection engine used by both.
- `spine.py` — minimal pose+tracking sanity check.

## Setup

Install the CUDA PyTorch build matching your GPU **first** (CUDA 12.8 shown; a
recent Blackwell-class GPU needs 12.8+):

```bash
python -m venv venv && source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Verify the GPU is seen:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# -> True <your GPU name>
```

## Run

```bash
python spine.py  sample.mp4   # Phase 1: confirm skeletons + tracking work
python detect.py sample.mp4   # Phase 2: the actual detector
```

Use `0` (or no arg) for webcam, or an `rtsp://...` URL for a live camera.

On startup `detect.py` asks two things:
1. **Quality mode** (type 1/2/3): Fast, Balanced, or Accurate — the
   speed-vs-accuracy trade-off. Press Enter for Balanced.
2. **Draw the shelf zones** with the mouse: drag a box, press ENTER, draw more,
   press ESC when done.

Every flag is recorded three ways: a live log panel in the web UI, a snapshot
image in `flags/`, and a row in `flags/flags.csv`
(`timestamp,person_id,level,detail,snapshot`).

## How the flag works

Two things build "intent": a wrist entering a **shelf zone**, or a wrist landing
on a **detected object** (holding). If either happened within `CONCEAL_WINDOW`
seconds, the same wrist moving to the body/bag flags at one of three levels:

- **CONCEAL** — the wrist **lingers** at the torso for `CONCEAL_DWELL` seconds:
  a tuck (item pushed into clothing). Highest confidence; works on garments
  because it's pure pose (no object needed). Fires once per torso "episode".
- **HIGH** — wrist reaches a carried **bag** (stash into bag).
- **MEDIUM** — wrist just touches the **torso** briefly (one per hand-to-body
  entry, not continuously).

Each flag carries a descriptive detail combining **what led up to it** and
**where the hand went**, e.g.:
- `held bottle -> into bag` (HIGH)
- `reached shelf -> to waistband/pocket` (MEDIUM)
- `held phone -> to chest/jacket` (MEDIUM)

The torso is split into **waistband/pocket** (lower) vs **chest/jacket** (upper)
so "hand to body" is no longer one vague label.

Using "was holding an object" as intent (not just the shelf reach) lets it flag
even when the shelf-touch frame was skipped at low FPS — so the stash is caught
sooner. Margins (`SHELF_MARGIN`, `TORSO_MARGIN`) also fire on the *approach*
rather than only when the hand is fully inside a box.

Flags are drawn on screen and logged (panel + `flags/flags.csv` + snapshot).

### Object "holding" — what it can and can't see

The detector marks a person as **holding** when a wrist overlaps a detected
object (shown in orange, counted in the HUD). This works for objects COCO knows:
bags, bottles, cups, phones, books, etc. **It does NOT detect clothing** — COCO
has no garment class, so a shirt lifted off a rack won't register as "held."
Detecting *any* grasped item regardless of class needs a **class-agnostic
hand–object interaction model** (e.g. 100DOH `hand_object_detector`) — see below.

Tune in `core.py`:
- `PRESETS[*]["imgsz"]` — inference resolution; the biggest FPS lever (smaller = faster)
- `OBJ_STRIDE`      — run object detection once per N frames (higher = faster, staler bag/held boxes; GPU presets 3–4 override to 1)
- `KP_CONF`         — min pose-keypoint confidence to trust a joint (higher = fewer false flags, drops occluded hands)
- `SMOOTH_ALPHA`    — keypoint EMA smoothing (1 = off); damps wrist jitter at zone/torso edges
- `TOUCH_MIN`       — seconds a wrist must hold at the torso before MEDIUM fires (kills swing-past flags)
- `CONCEAL_WINDOW`  — seconds allowed between reach/hold and stash
- `SHELF_MARGIN_BH` / `TORSO_MARGIN_BH` / `HELD_MARGIN_BH` / `BAG_MARGIN_BH` —
  approach margins as **fractions of person height** (scale-invariant: near and
  far people get the same effective tolerance; 0.055 ≈ 25 px on a 450-px person)
- `HELD_CLASSES`    — which object classes count as graspable
- `FLAG_COOLDOWN`, `CONF`, `BAG_CONF`

Tracking uses `bytetrack_custom.yaml` (track_buffer 90 ≈ 3 s at 30 fps) so a
person's ID — and all their reach/dwell/cooldown state — survives walking
behind a shelf. Delete the file to fall back to the ultralytics default.

Presets: **Fast/Balanced** = nano/medium at low res (CPU-friendly).
**Accurate** = medium @1280. **Max (GPU)** = largest downloadable pose weight
(x → l → m fallback) @1280 with FP16 — needs an NVIDIA GPU; on the GPU presets
object detection runs every frame (`obj_stride: 1`). FP16 (`quantize="fp16"`)
is enabled automatically on CUDA.

## Measuring accuracy (eval.py)

Label your test clips once, then every threshold tweak becomes a measured
before/after instead of eyeballing:

```bash
python eval.py --labels labels.csv --clips path/to/clips
```

`labels.csv` — one row per *expected* flag window (blank window = the clip must
stay silent; optional `zone` column `x1:y1:x2:y2` sets the shelf zone):

```csv
clip,start_s,end_s,expected,zone
theft1.mp4,4.0,9.5,any,
theft1.mp4,14.0,18.0,CONCEAL,
browsing.mp4,,,,
```

Output: per-clip hits / misses / false-positives and overall precision + recall.
Every run also saves a self-describing report (device, model, all knob values,
results) to `eval_runs/eval_<timestamp>.txt` — that file is what you share when
comparing runs across machines.
Tuning loop: sweep one knob at a time (`KP_CONF` 0.25–0.5, `TOUCH_MIN`
0.15–0.4, the `*_BH` margins) and keep the best precision/recall point.
Acceptance bar for any change: false positives strictly down, misses not up.

### Behavioral signals (WATCH level)

Beyond the concealment flags, per-person **movement/posture** signals build a
suspicion picture. These log at a separate **WATCH** level (cyan) and reuse the
tracking, so they're cheap:

- **Loitering** — stayed in a tight area for `LOITER_SECONDS`.
- **Repeated reaching** — `REACH_THRESHOLD` shelf reaches within `REACH_WINDOW`.
- **Crouch / bending** — person box goes wide/short (`CROUCH_ASPECT`).
- **Sudden fast movement** — speed over `FLEE_SPEED` (grab-and-go).
- **Pacing / casing** — high path length but little net displacement.

Distances are measured in **body-heights**, so thresholds hold across camera
zoom. The HUD also shows **unique visitors** and **people currently in a zone**.
All these thresholds are constants at the top of `core.py` — expect to tune them
to your camera; they're heuristics, not trained detectors.

## Where it can go next

- **Class-agnostic holding:** integrate a hand–object interaction model
  (100DOH / hands23) to detect a hand grasping *anything*, including clothing.
- **Learned actions:** feed keypoint sequences into ST-GCN (MMAction2) or an LSTM
  to learn "concealment" as a motion instead of hand-coded geometry.
- **Anomaly detection:** train on normal shopping motion, flag deviations
  (UCF-Crime + RTFM) to catch behaviors you didn't hand-code.
