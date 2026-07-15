"""
Shared detection engine used by both the CLI (detect.py) and the web UI (app.py).

Pipeline: YOLO26-Pose + ByteTrack (people + IDs) + YOLO26 (bags) + heuristic
"reach-then-stash" rule -> scored flag + snapshot + on-frame HUD.
"""
import os
import time
import datetime
from collections import defaultdict, deque
from math import hypot

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Pick the best available device: NVIDIA (CUDA) -> Apple Silicon (MPS) -> CPU.
_mps = getattr(torch.backends, "mps", None)
if torch.cuda.is_available():
    DEVICE = 0
elif _mps is not None and _mps.is_available():
    DEVICE = "mps"          # Apple Silicon GPU (M-series Macs)
else:
    DEVICE = "cpu"
# FP16 inference on CUDA: ~2x throughput, same accuracy (None = full FP32)
QUANT = "fp16" if DEVICE == 0 else None

# custom ByteTrack config (longer track buffer = IDs survive occlusion, which
# keeps per-person state alive). Falls back to the ultralytics default if the
# file is missing.
_TRACKER_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "bytetrack_custom.yaml")
if not os.path.exists(_TRACKER_CFG):
    _TRACKER_CFG = "bytetrack.yaml"

# ---- quality presets: pose model + bag model + inference resolution ---------
# imgsz is the biggest speed lever: smaller = faster (more FPS), less precise.
PRESETS = {
    "1": {
        "name": "Fast",
        "desc": "Smoothest video, lowest accuracy. Good on weaker PCs.",
        "pose": "yolo26n-pose.pt", "obj": "yolo26n.pt", "imgsz": 448,
    },
    "2": {
        "name": "Balanced (recommended)",
        "desc": "Solid accuracy at real-time speed. Best for most demos.",
        "pose": "yolo26m-pose.pt", "obj": "yolo26m.pt", "imgsz": 640,
    },
    "3": {
        "name": "Accurate",
        "desc": "Best detection, heaviest. Best on a strong GPU.",
        # medium pose weight at high resolution: strong accuracy without the
        # x-model's VRAM/compute cost (that's what preset 4 is for).
        "pose": "yolo26m-pose.pt", "obj": "yolo26m.pt", "imgsz": 1280,
        "obj_stride": 1,
    },
    "4": {
        "name": "Max (GPU)",
        "desc": "Largest pose model @1280, FP16. Needs a strong NVIDIA GPU.",
        # fallback chain: the x/l weights may not be downloadable everywhere;
        # the first one that loads wins (m is always on disk).
        "pose": ["yolo26x-pose.pt", "yolo26l-pose.pt", "yolo26m-pose.pt"],
        "obj": "yolo26m.pt", "imgsz": 1280,
        "obj_stride": 1,
    },
}
DEFAULT_PRESET = "2"

# ---- tuning knobs -----------------------------------------------------------
CONF = 0.4
KP_CONF = 0.3           # min per-joint confidence to trust a keypoint coordinate
SMOOTH_ALPHA = 0.55     # EMA weight of the NEWEST keypoint sample (1 = no
                        # smoothing). Damps joint jitter that otherwise makes
                        # wrists flicker across zone/torso edges -> noise flags.
OBJ_STRIDE = 4          # run the object model once per N processed frames (reuse
                        # boxes in between): bags/held items barely move, so this
                        # ~halves inference cost. Pose/tracking still runs every
                        # frame. GPU presets override this to 1 (see PRESETS).
BAG_CONF = 0.6           # bags need higher confidence (shelves fool the model)
CONCEAL_WINDOW = 4.0     # sec: max gap between shelf-reach and stash
FLAG_COOLDOWN = 3.0      # sec: don't re-flag the same person continuously
# concealment DWELL: a hand that LINGERS at the torso = tucking an item into
# clothing (works on garments, which object detection can't see).
CONCEAL_DWELL = 0.6      # sec a hand must stay at the torso to count as a tuck
CONCEAL_GAP = 1.5        # sec tolerance so frame-skips don't reset the dwell
TOUCH_MIN = 0.25         # sec a wrist must stay at the torso before MEDIUM
                         # fires -- a hand swinging past no longer flags
# margins let flags fire on the APPROACH (earlier), and survive low frame rates
# where the exact "hand inside the box" frame is skipped. They're fractions of
# PERSON HEIGHT (scale-invariant): fixed pixel margins over-flag distant people
# and under-flag close ones. 0.055 ~= 25 px on a 450-px-tall person.
SHELF_MARGIN_BH = 0.055  # reach that lands just outside a shelf zone
TORSO_MARGIN_BH = 0.055  # "hand to body" fires as the hand nears the torso
HELD_MARGIN_BH = 0.055   # wrist-to-object distance that counts as "holding"
BAG_MARGIN_BH = 0.065    # wrist-to-bag distance for a stash
# only count a bag if it overlaps a tracked person (i.e. carried, not on a shelf)
BAG_MUST_BE_ON_PERSON = True

# ---- behavioral signals (all reuse per-person tracking) ---------------------
# distances are in "body heights" so they're scale-invariant across camera zoom.
BEHAVIOR_COOLDOWN = 6.0     # sec: don't repeat the same behavior per person
LOITER_SECONDS = 8.0        # stayed in a small area at least this long
LOITER_RADIUS = 1.4         # body-heights: how tight "a small area" is
REACH_WINDOW = 20.0         # sec window for counting shelf reaches
REACH_THRESHOLD = 3         # this many reaches in the window -> flag
CROUCH_ASPECT = 0.85        # person box width/height above this -> crouch/bend
FLEE_SPEED = 2.2            # body-heights/sec -> "sudden fast movement"
PACE_WINDOW = 6.0           # sec window for pacing detection
PACE_MIN_SECONDS = 4.0      # must span at least this long
PACE_RATIO = 3.5            # path length / net displacement above this -> pacing
HIST_LEN = 120              # per-person motion-history samples kept

# COCO-17 keypoint indices (pose)
L_WRIST, R_WRIST = 9, 10
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 5, 6, 11, 12
# COCO-80 detection class ids (objects)
BAG_CLASSES = [24, 26, 28]  # backpack, handbag, suitcase
# graspable/portable objects that count as "held" if a hand is on them.
# NOTE: COCO has no "clothing" class, so garments on a rack won't be detected
# here — that needs the class-agnostic hand-object model (see README).
HELD_CLASSES = [24, 26, 28, 39, 40, 41, 63, 64, 66, 67, 73, 76, 77,
                44, 45, 46, 47, 84]  # bags, bottle/cup, phone, book, etc.


def in_box(pt, box, margin=0):
    x, y = pt
    x1, y1, x2, y2 = box
    return (x1 - margin) <= x <= (x2 + margin) and \
           (y1 - margin) <= y <= (y2 + margin)


def boxes_overlap(a, b):
    """True if two (x1,y1,x2,y2) rectangles intersect."""
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def kp_ok(conf_row, idx):
    """True if the pose model is confident enough about keypoint `idx`."""
    return conf_row[idx] >= KP_CONF


def torso_box(kps, conf_row):
    """Rough torso + waistband region from shoulders and hips.

    Built only from keypoints the model is confident about (a missing joint
    otherwise reports (0,0) and drags the box to the frame corner). Needs both
    shoulders + at least one hip (3 of 4) for a meaningful torso, else None.
    """
    idx = [i for i in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)
           if kp_ok(conf_row, i)]
    if not (kp_ok(conf_row, L_SHOULDER) and kp_ok(conf_row, R_SHOULDER)
            and len(idx) >= 3):
        return None
    xs = [kps[i][0] for i in idx]
    ys = [kps[i][1] for i in idx]
    return (min(xs), min(ys), max(xs), max(ys))


def body_region(wrist, tb):
    """Which part of the torso a wrist is in: lower = waistband, upper = chest."""
    mid_y = (tb[1] + tb[3]) / 2
    return "waistband/pocket" if wrist[1] >= mid_y else "chest/jacket"


def load_model(weights):
    """Load the first weight that resolves. `weights` is a filename or a
    fallback list -- the biggest weights aren't downloadable on every machine,
    so e.g. the Max preset tries x -> l -> m and takes the first that loads."""
    names = [weights] if isinstance(weights, str) else list(weights)
    last_err = None
    for name in names:
        try:
            return YOLO(name)
        except Exception as e:
            print(f"[setup] {name} unavailable ({e}); trying next fallback")
            last_err = e
    raise last_err


def read_first_frame(source):
    """Open the source once and grab a frame, or None if it can't be opened."""
    cap = cv2.VideoCapture(source)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def draw_hud(frame, stats):
    """Semi-transparent side panel: live counts + legend + FPS."""
    h, w = frame.shape[:2]
    pw = 210
    overlay = frame.copy()
    cv2.rectangle(overlay, (w - pw, 0), (w, h), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    x = w - pw + 15
    rows = [
        ("POSE DETECTION", (255, 255, 255), 0.6),
        ("", None, 0),
        (f"People now:    {stats['people']}", (200, 200, 200), 0.5),
        (f"Unique seen:   {stats['unique']}", (200, 200, 200), 0.5),
        (f"In zone:       {stats['in_zone']}", (200, 200, 200), 0.5),
        (f"Holding obj:   {stats['holding']}", (0, 200, 255), 0.5),
        ("", None, 0),
        (f"Flags: {stats['flags']} (H{stats['high']}/M{stats['medium']})",
         (255, 255, 255), 0.5),
        (f"CONCEAL:       {stats['conceal']}", (60, 60, 255), 0.5),
        (f"Watch events:  {stats['watch']}", (0, 255, 255), 0.5),
        ("", None, 0),
        (f"FPS: {stats['fps']:.1f}", (150, 255, 150), 0.5),
        ("", None, 0),
        ("shelf zone", (255, 200, 0), 0.45),
        ("bag detected", (0, 255, 0), 0.45),
        ("holding object", (0, 200, 255), 0.45),
        ("watch behavior", (0, 255, 255), 0.45),
    ]
    y = 36
    for text, color, scale in rows:
        if text:
            cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, color, 1, cv2.LINE_AA)
        y += 27


class PoseDetector:
    """Stateful per-session detector. Feed it a source; iterate annotated frames."""

    def __init__(self, preset_key="2", use_bags=True, shelf_zones=None,
                 snapshot_dir="flags", target_fps=0):
        p = PRESETS.get(preset_key, PRESETS[DEFAULT_PRESET])
        self.pose_model = load_model(p["pose"])
        self.obj_model = load_model(p["obj"]) if use_bags else None
        self.imgsz = p["imgsz"]
        self.obj_stride = p.get("obj_stride", OBJ_STRIDE)
        # one-line setup banner: confirms which device/model actually loaded
        # (copy this line when reporting results from another machine).
        dev = "cuda" if DEVICE == 0 else DEVICE
        pose_loaded = os.path.basename(str(
            getattr(self.pose_model, "ckpt_path", p["pose"])))
        print(f"[setup] preset={p['name']} device={dev} fp16={QUANT or 'off'} "
              f"pose={pose_loaded} imgsz={self.imgsz} obj_stride={self.obj_stride}")
        self.target_fps = target_fps   # 0 = process every frame (max); live-adjustable
        self.use_bags = use_bags
        self.shelf_zones = [tuple(z) for z in (shelf_zones or [])]
        self.snapshot_dir = snapshot_dir
        os.makedirs(snapshot_dir, exist_ok=True)

        # object detection is strided (obj_stride): cache the last boxes between
        # runs so every frame still has a full object list to reason over.
        self._obj_frame = 0
        self.last_objects = []
        # per-track EMA-smoothed keypoints: tid -> (last_seen_time, 17x2 array)
        self.kp_smooth = {}
        self.last_shelf_touch = defaultdict(float)
        self.last_reach_side = defaultdict(float)  # (tid, "L"/"R") -> last reach time
        self.last_hold = defaultdict(float)    # last time this person held an object
        self.last_flag = defaultdict(float)
        # concealment-dwell state (hand lingering at the torso = a tuck)
        self.last_torso_in = defaultdict(float)
        self.torso_in_since = defaultdict(float)
        self.conceal_emitted = defaultdict(bool)
        self.medium_emitted = defaultdict(bool)   # one MEDIUM per torso entry
        # behavioral state
        self.track_hist = defaultdict(lambda: deque(maxlen=HIST_LEN))  # (t,cx,cy,ph)
        self.reach_times = defaultdict(lambda: deque(maxlen=20))       # shelf-reach times
        self.in_shelf_prev = defaultdict(bool)                          # rising-edge reach
        self.last_behavior = defaultdict(float)                         # (tid,name)->time
        self.seen_ids = set()                                           # unique visitors
        self.stats = {"people": 0, "unique": 0, "in_zone": 0, "holding": 0,
                      "flags": 0, "conceal": 0, "high": 0, "medium": 0,
                      "watch": 0, "fps": 0.0}
        self.prev_t = time.time()

        # per-flag record: in memory (for the UI) + a CSV file (for keeping)
        self.events = []
        self.log_path = os.path.join(snapshot_dir, "flags.csv")
        if not os.path.exists(self.log_path):
            with open(self.log_path, "w", encoding="utf-8") as f:
                f.write("timestamp,person_id,level,detail,snapshot\n")

    def _log_flag(self, tid, level_short, detail, snapshot):
        """Record one flag: append to the CSV and the in-memory list."""
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        event = {"time": ts, "id": int(tid), "level": level_short,
                 "detail": detail, "snapshot": snapshot}
        self.events.append(event)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"{ts},{tid},{level_short},{detail},{snapshot}\n")

    def _emit_flag(self, tid, level, color, detail, frame, now):
        """Draw + log a concealment flag (CONCEAL / HIGH / MEDIUM)."""
        self.stats["flags"] += 1
        self.stats[{"CONCEAL": "conceal", "HIGH": "high",
                    "MEDIUM": "medium"}[level]] += 1
        cv2.putText(frame, f"REVIEW id{tid} {level}: {detail}", (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        fname = f"flag_id{tid}_{int(now * 1000)}.jpg"
        cv2.imwrite(os.path.join(self.snapshot_dir, fname), frame)
        self._log_flag(tid, level, detail, fname)
        print(f"[REVIEW] person {tid} {level}: {detail} -> {fname}")

    def _behavior(self, tid, name, detail, frame, box, now):
        """Emit a WATCH-level behavioral event (loiter/pacing/etc.), per-person
        cooldown-gated, drawn near the person and logged like a flag."""
        key = (tid, name)
        if now - self.last_behavior[key] < BEHAVIOR_COOLDOWN:
            return
        self.last_behavior[key] = now
        self.stats["watch"] += 1
        x, y = int(box[0]), int(box[1])
        cv2.putText(frame, f"WATCH id{tid}: {detail}", (x, max(y - 8, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        fname = f"watch_id{tid}_{int(now * 1000)}.jpg"
        cv2.imwrite(os.path.join(self.snapshot_dir, fname), frame)
        self._log_flag(tid, "WATCH", detail, fname)
        print(f"[WATCH] person {tid}: {detail} -> saved {fname}")

    def _check_behaviors(self, tid, now, cx, cy, ph, aspect, box, frame):
        """Movement/posture signals derived from the per-person motion history."""
        hist = self.track_hist[tid]

        # repeated shelf reaching within the window
        recent = [t for t in self.reach_times[tid] if now - t <= REACH_WINDOW]
        if len(recent) >= REACH_THRESHOLD:
            self._behavior(tid, "reach", f"reached shelf {len(recent)}x",
                           frame, box, now)

        # crouch / bend (person box is wide relative to its height)
        if aspect > CROUCH_ASPECT:
            self._behavior(tid, "crouch", "crouching / bending", frame, box, now)

        # loitering: stayed within a tight area for LOITER_SECONDS
        win = [h for h in hist if now - h[0] <= LOITER_SECONDS]
        if len(win) >= 2 and (win[-1][0] - win[0][0]) >= LOITER_SECONDS:
            xs = [h[1] for h in win]
            ys = [h[2] for h in win]
            spread = hypot(max(xs) - min(xs), max(ys) - min(ys))
            if spread < LOITER_RADIUS * ph:
                secs = int(win[-1][0] - win[0][0])
                self._behavior(tid, "loiter", f"loitering ~{secs}s",
                               frame, box, now)

        # sudden fast movement (grab-and-go), in body-heights per second
        if len(hist) >= 2:
            t0, x0, y0, _ = hist[-2]
            dt = now - t0
            if dt > 0 and hypot(cx - x0, cy - y0) / dt / ph > FLEE_SPEED:
                self._behavior(tid, "fast", "sudden fast movement",
                               frame, box, now)

        # pacing / casing: high path length but little net displacement
        pw = [h for h in hist if now - h[0] <= PACE_WINDOW]
        if len(pw) >= 3 and (pw[-1][0] - pw[0][0]) >= PACE_MIN_SECONDS:
            path = sum(hypot(pw[i][1] - pw[i - 1][1], pw[i][2] - pw[i - 1][2])
                       for i in range(1, len(pw)))
            net = hypot(pw[-1][1] - pw[0][1], pw[-1][2] - pw[0][2])
            if net > 1 and path > ph and (path / net) > PACE_RATIO:
                self._behavior(tid, "pace", "pacing / casing area",
                               frame, box, now)

    def _detect_objects(self, frame):
        """One detection pass for all graspable objects (bags + held items)."""
        if self.obj_model is None:
            return []
        res = self.obj_model(frame, classes=HELD_CLASSES, conf=CONF,
                             imgsz=self.imgsz, device=DEVICE, quantize=QUANT,
                             verbose=False)[0]
        objs = []
        if res.boxes is not None:
            xyxy = res.boxes.xyxy.cpu().numpy()
            cls = res.boxes.cls.cpu().numpy()
            conf = res.boxes.conf.cpu().numpy()
            for b, c, cf in zip(xyxy, cls, conf):
                objs.append({"box": tuple(int(v) for v in b), "cls": int(c),
                             "conf": float(cf), "name": res.names[int(c)]})
        return objs

    def run(self, source):
        """Generator: yields an annotated BGR frame. Honors self.target_fps by
        sampling input frames (skipping inference on the rest) so weak machines
        can process, e.g., 1 fps instead of every frame. Tracking IDs persist
        across the sampled frames."""
        cap = cv2.VideoCapture(source)
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or src_fps <= 0 or src_fps > 120:
            src_fps = 30.0
        frames_since = 1 << 30  # process the very first frame
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                tf = self.target_fps
                stride = max(1, round(src_fps / tf)) if tf and tf > 0 else 1
                frames_since += 1
                if frames_since < stride:
                    continue          # skip -> no inference, saves compute
                frames_since = 0
                res = self.pose_model.track(
                    frame, persist=True, tracker=_TRACKER_CFG,
                    conf=CONF, imgsz=self.imgsz, device=DEVICE, quantize=QUANT,
                    verbose=False)
                yield self._process(res[0])
        finally:
            cap.release()

    def _process(self, r):
        frame = r.plot()  # skeletons + track IDs
        now = time.time()
        self.stats["fps"] = 0.9 * self.stats["fps"] + \
            0.1 * (1.0 / max(now - self.prev_t, 1e-6))
        self.prev_t = now

        for z in self.shelf_zones:
            cv2.rectangle(frame, z[:2], z[2:], (255, 200, 0), 2)

        person_boxes = []
        if r.boxes is not None and r.boxes.xyxy is not None:
            person_boxes = [tuple(int(v) for v in b)
                            for b in r.boxes.xyxy.cpu().numpy()]

        # object detection every obj_stride frames; reuse the boxes in between.
        if self.obj_model is not None and self._obj_frame % self.obj_stride == 0:
            self.last_objects = self._detect_objects(r.orig_img)
        self._obj_frame += 1
        objects = self.last_objects
        # carried bags = bag-class objects, confident, overlapping a person
        bags = [o["box"] for o in objects
                if o["cls"] in BAG_CLASSES and o["conf"] >= BAG_CONF and
                (not BAG_MUST_BE_ON_PERSON or
                 any(boxes_overlap(o["box"], p) for p in person_boxes))]
        for b in bags:
            cv2.rectangle(frame, b[:2], b[2:], (0, 255, 0), 2)
            cv2.putText(frame, "bag", (b[0], b[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        self.stats["people"] = 0
        self.stats["holding"] = 0
        if r.keypoints is not None and r.boxes.id is not None:
            ids = r.boxes.id.int().tolist()
            kpts = r.keypoints.xy.cpu().numpy()
            kconf = (r.keypoints.conf.cpu().numpy()
                     if r.keypoints.conf is not None
                     else np.ones(kpts.shape[:2]))  # no conf -> trust all joints
            self.stats["people"] = len(ids)

            self.stats["in_zone"] = 0
            for tid, kps, conf_row, box in zip(ids, kpts, kconf, person_boxes):
                # per-person geometry + motion history
                x1, y1, x2, y2 = box
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                ph = max(y2 - y1, 1)                 # person height (px)
                aspect = (x2 - x1) / ph              # wide/short -> crouch
                self.track_hist[tid].append((now, cx, cy, ph))
                self.seen_ids.add(tid)
                if any(in_box((cx, cy), z) for z in self.shelf_zones):
                    self.stats["in_zone"] += 1

                # margins scale with the person's on-screen height so near and
                # far people get the same effective reach/touch tolerance.
                shelf_m = SHELF_MARGIN_BH * ph
                torso_m = TORSO_MARGIN_BH * ph
                held_m = HELD_MARGIN_BH * ph
                bag_m = BAG_MARGIN_BH * ph

                # EMA-smooth keypoints per track: raw joints jitter frame to
                # frame, flickering wrists across zone/torso edges and firing
                # noise flags. Only confident joints update the smoothed value;
                # a stale entry (track lost > CONCEAL_GAP) restarts from raw.
                prev = self.kp_smooth.get(tid)
                if prev is not None and now - prev[0] <= CONCEAL_GAP:
                    sm = prev[1]
                    upd = conf_row >= KP_CONF
                    sm[upd] = (SMOOTH_ALPHA * kps[upd]
                               + (1 - SMOOTH_ALPHA) * sm[upd])
                else:
                    sm = kps.astype(np.float64).copy()
                self.kp_smooth[tid] = (now, sm)
                kps = sm

                # only trust wrists the model is actually confident about; a
                # missing wrist reports (0,0) and otherwise fires phantom flags.
                wrists = [(kps[i], side) for i, side in
                          ((L_WRIST, "L"), (R_WRIST, "R")) if kp_ok(conf_row, i)]
                tb = torso_box(kps, conf_row)

                # is a wrist on/near a detected object? -> holding
                held = None
                for w, _side in wrists:
                    for o in objects:
                        if in_box(w, o["box"], held_m):
                            held = o
                            break
                    if held:
                        break
                if held:
                    self.last_hold[tid] = now
                    self.stats["holding"] += 1
                    hb = held["box"]
                    cv2.rectangle(frame, hb[:2], hb[2:], (0, 200, 255), 2)
                    cv2.putText(frame, "holding object",
                                (hb[0], hb[1] - 6), cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, (0, 200, 255), 1)

                # A genuine reach = a hand in a shelf zone AND extended away
                # from the body (not just resting near the torso). Without this
                # guard a close-up webcam at a desk fires constantly, because
                # hands naturally sit near the torso and (in whole-frame mode)
                # are always "in a shelf zone" too.
                reaching = False
                for w, side in wrists:
                    if (any(in_box(w, z, shelf_m) for z in self.shelf_zones)
                            and not (tb is not None and in_box(w, tb))):
                        reaching = True
                        self.last_reach_side[(tid, side)] = now   # per-hand
                if reaching:
                    self.last_shelf_touch[tid] = now
                    if not self.in_shelf_prev[tid]:
                        self.reach_times[tid].append(now)
                self.in_shelf_prev[tid] = reaching

                self._check_behaviors(tid, now, cx, cy, ph, aspect, box, frame)

                # where did the hand go? (destination)
                near_bag = any(in_box(w, b, bag_m)
                               for w, _s in wrists for b in bags)
                # a "hand to body" wrist must be at the torso AND pulled back
                # away from the merchandise -- a hand still inside a shelf zone
                # is reaching, not concealing (2D flattens depth, so a hand at a
                # table in front of the waist otherwise looks like a tuck).
                torso_wrist, torso_side = None, None
                if tb is not None:
                    for w, side in wrists:
                        if (in_box(w, tb, torso_m) and
                                not any(in_box(w, z) for z in self.shelf_zones)):
                            torso_wrist, torso_side = w, side
                            break

                # concealment DWELL: how long a hand has lingered at the torso.
                # A tuck lingers; a hand swinging past does not. Tracked in wall
                # time and tolerant of frame-skips (CONCEAL_GAP).
                if torso_wrist is not None:
                    if now - self.last_torso_in[tid] > CONCEAL_GAP:
                        self.torso_in_since[tid] = now       # new dwell episode
                        self.conceal_emitted[tid] = False
                        self.medium_emitted[tid] = False
                    self.last_torso_in[tid] = now
                    dwell = now - self.torso_in_since[tid]
                else:
                    dwell = 0.0

                # intent = recently reached a shelf OR was holding an object.
                reached = now - self.last_shelf_touch[tid] < CONCEAL_WINDOW
                was_holding = now - self.last_hold[tid] < CONCEAL_WINDOW
                if not (reached or was_holding):
                    continue
                intent = "held an object" if was_holding else "reached shelf"
                cooldown_ok = now - self.last_flag[tid] >= FLAG_COOLDOWN

                # the tucking hand must be the SAME hand that took from the shelf
                # (or was holding). This rejects a hand merely resting at the
                # waist while the OTHER hand browses.
                same_hand = torso_side is not None and (
                    was_holding or
                    now - self.last_reach_side[(tid, torso_side)] < CONCEAL_WINDOW)

                if near_bag and cooldown_ok:
                    self.last_flag[tid] = now
                    self._emit_flag(tid, "HIGH", (0, 0, 255),
                                    f"{intent} -> into bag", frame, now)
                elif torso_wrist is not None and same_hand:
                    region = body_region(torso_wrist, tb)
                    # a sustained dwell = tucking into clothing -> CONCEAL.
                    # fires once per dwell episode, bypassing the normal cooldown.
                    if dwell >= CONCEAL_DWELL and not self.conceal_emitted[tid]:
                        self.conceal_emitted[tid] = True
                        self.last_flag[tid] = now
                        self._emit_flag(
                            tid, "CONCEAL", (0, 0, 150),
                            f"possible concealment ({region})", frame, now)
                    elif (dwell >= TOUCH_MIN and
                          not self.medium_emitted[tid] and cooldown_ok):
                        # one MEDIUM per torso entry (not continuously), and only
                        # after a brief hold -- a hand swinging past doesn't flag
                        self.medium_emitted[tid] = True
                        self.last_flag[tid] = now
                        self._emit_flag(tid, "MEDIUM", (0, 140, 255),
                                        f"{intent} -> to {region}", frame, now)

        self.stats["unique"] = len(self.seen_ids)
        draw_hud(frame, self.stats)
        return frame
