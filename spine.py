"""
Phase 1 — perception spine.
YOLO26-Pose + ByteTrack: draw skeletons with stable per-person track IDs.
Run this first to confirm your feed + GPU + tracking work.

Usage:
    python spine.py                 # webcam (device 0)
    python spine.py sample.mp4      # a video file
    python spine.py rtsp://...      # a live CCTV stream
"""
import sys
import torch
from ultralytics import YOLO


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else "0"
    if source == "0":
        source = 0  # webcam index, not a filename

    _mps = getattr(torch.backends, "mps", None)
    device = (0 if torch.cuda.is_available()
              else "mps" if _mps is not None and _mps.is_available()
              else "cpu")
    model = YOLO("yolo26m-pose.pt")  # auto-downloads on first run
    model.track(
        source=source,
        tracker="bytetrack.yaml",
        conf=0.4,
        device=device,   # NVIDIA GPU if present, else CPU
        show=True,       # live window with skeletons + IDs
        stream=False,
    )


if __name__ == "__main__":
    main()
