"""
CLI runner for the pose detection demo (terminal, no browser).
For the web UI instead, run:  python app.py

Usage:
    python detect.py                 # webcam
    python detect.py sample.mp4      # video file
    python detect.py rtsp://...      # live stream

On startup: pick a quality mode, then draw shelf zones with the mouse
(drag a box, ENTER to confirm, draw more, ESC when done).
"""
import sys

import cv2

from core import PoseDetector, read_first_frame, PRESETS, DEFAULT_PRESET


def choose_preset():
    """Plain-language menu for the speed/accuracy trade-off. Returns a key."""
    print("\nChoose a quality mode:")
    for key, p in PRESETS.items():
        print(f"  {key}) {p['name']:<24} {p['desc']}")
    keys = sorted(PRESETS)
    choice = input(
        f"Enter {keys[0]}-{keys[-1]} [default {DEFAULT_PRESET}]: ").strip()
    key = choice if choice in PRESETS else DEFAULT_PRESET
    p = PRESETS[key]
    pose = p["pose"] if isinstance(p["pose"], str) else p["pose"][0]
    print(f"-> {p['name']}: pose={pose}, bags={p['obj']}\n")
    return key


def pick_zones(frame):
    """Let the user draw shelf ROIs with the mouse on the given frame."""
    print("Draw shelf zones: drag a box, ENTER to confirm, "
          "draw more, then ESC when done.")
    rois = cv2.selectROIs("Select shelf zones", frame, showCrosshair=False)
    cv2.destroyWindow("Select shelf zones")
    return [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h in rois]


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else 0
    preset_key = choose_preset()

    frame0 = read_first_frame(source)
    if frame0 is None:
        print("\nERROR: couldn't open the video source.")
        if source == 0:
            print("No webcam was detected on this PC.")
            print("Pass a video file instead, e.g.:  run.bat sample.mp4")
        else:
            print(f"Check the file path or stream URL: {source}")
        return

    zones = pick_zones(frame0)
    print(f"{len(zones)} shelf zone(s) defined.")

    detector = PoseDetector(preset_key=preset_key, use_bags=True,
                            shelf_zones=zones)
    for frame in detector.run(source):
        cv2.imshow("pose detection demo (ESC to quit)", frame)
        if cv2.waitKey(1) == 27:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
