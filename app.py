"""
Local web UI for the pose detection demo.

Run:  python app.py     (then open http://127.0.0.1:5000 )
Or double-click web.bat on Windows.

Flow: pick quality -> upload a video OR use the webcam -> draw shelf zones on
the first frame -> live annotated stream. Everything runs on this machine, so
"webcam" uses this PC's camera and the browser just shows the result.
"""
import os
import base64
import webbrowser
from threading import Timer

import cv2
from flask import (Flask, request, jsonify, Response, render_template,
                   send_from_directory)

from core import PoseDetector, read_first_frame, PRESETS

app = Flask(__name__)
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# single-user local app -> module-level state is fine
state = {"source": None, "preset": "2", "use_bags": True, "detector": None}


@app.route("/")
def index():
    return render_template("index.html", presets=PRESETS)


@app.route("/setup", methods=["POST"])
def setup():
    """Prepare the source and return its first frame for zone drawing."""
    state["preset"] = request.form.get("preset", "2")
    state["use_bags"] = request.form.get("use_bags", "1") == "1"

    if request.form.get("src_type") == "webcam":
        source = 0
    else:
        f = request.files.get("video")
        if not f or f.filename == "":
            return jsonify({"ok": False, "error": "No video file chosen."}), 400
        source = os.path.join(UPLOAD_DIR, f.filename)
        f.save(source)

    frame = read_first_frame(source)
    if frame is None:
        msg = ("No webcam detected on this PC." if source == 0
               else "Could not open that video file.")
        return jsonify({"ok": False, "error": msg}), 400

    state["source"] = source
    ok, buf = cv2.imencode(".jpg", frame)
    h, w = frame.shape[:2]
    return jsonify({"ok": True, "w": w, "h": h,
                    "image": base64.b64encode(buf).decode()})


@app.route("/start", methods=["POST"])
def start():
    """Build the detector with the drawn zones. Zones are native-pixel coords."""
    zones = request.json.get("zones", [])
    fps = float(request.json.get("fps", 0) or 0)
    state["detector"] = PoseDetector(
        preset_key=state["preset"], use_bags=state["use_bags"],
        shelf_zones=zones, target_fps=fps)
    return jsonify({"ok": True})


@app.route("/set_fps", methods=["POST"])
def set_fps():
    """Live-adjust the processing frame rate (0 = max)."""
    det = state["detector"]
    if det is not None:
        det.target_fps = float(request.json.get("fps", 0) or 0)
    return jsonify({"ok": True})


def mjpeg():
    det = state["detector"]
    for frame in det.run(state["source"]):
        ok, buf = cv2.imencode(".jpg", frame)
        if not ok:
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
               + buf.tobytes() + b"\r\n")


@app.route("/video_feed")
def video_feed():
    if state["detector"] is None:
        return "Detector not started", 409
    return Response(mjpeg(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/stats")
def stats():
    det = state["detector"]
    return jsonify(det.stats if det else {})


@app.route("/flags")
def flags():
    """Full list of flag events this session (newest last)."""
    det = state["detector"]
    return jsonify(det.events if det else [])


@app.route("/snapshot/<path:name>")
def snapshot(name):
    """Serve a saved flag snapshot image."""
    return send_from_directory(os.path.abspath("flags"), name)


if __name__ == "__main__":
    url = "http://127.0.0.1:5000"
    Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"\nOpen {url} in your browser if it doesn't pop up.\n")
    app.run(host="127.0.0.1", port=5000, threaded=True)
