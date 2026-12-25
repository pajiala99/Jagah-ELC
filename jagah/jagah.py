#!/usr/bin/env python3
"""Jagah: real-time library seat-hogging monitor on a Jetson Nano.

Extends the ELC object-detection pipeline (ultralytics YOLOv8n inside the
l4t-pytorch docker) from "detect objects in one image" to a live camera
application: it watches seat zones and flags seats that are kept "reserved"
by a bag or bottle while nobody is sitting there.

Run inside the docker (after set.sh):
    cd /home/ultralytics
    python3 /home/test/jagah/jagah.py --limit 20 --duration 60
Seat states and events print in the terminal; the annotated video is saved
to /home/test/jagah_runs/<timestamp>/jagah_run.mp4.

Python 3.6 / OpenCV 3.2 compatible on purpose (that is what the container has).
"""
import argparse
import csv
import functools
import json
import os
import platform
import tempfile
import sys
import threading
import time

print = functools.partial(print, flush=True)  # noqa: A001  show events live even when piped to a log

HERE = os.path.dirname(os.path.abspath(__file__))
# The ELC set.sh clones ultralytics v8.0.20 into /home/ultralytics without pip-installing it.
for _p in ("/home/ultralytics",):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
sys.path.insert(0, HERE)

import cv2  # noqa: E402

from seatlogic import (FREE, IN_USE, HELD, HOGGED, ITEM_CLASSES, PERSON_CLASSES,  # noqa: E402
                       Detection, SeatMonitor, fmt_secs)

ZONES_FILE = os.path.join(HERE, "zones.json")
DEFAULT_ZONES = [       # used when only the two .py files were copied over
    {"name": "Seat A", "rect": [0.03, 0.30, 0.48, 0.98]},
    {"name": "Seat B", "rect": [0.52, 0.30, 0.97, 0.98]},
]

# BGR colours per state
COL = {FREE: (127, 178, 63), IN_USE: (247, 142, 79), HELD: (58, 163, 240), HOGGED: (77, 72, 229)}
LABEL = {FREE: "FREE", IN_USE: "IN USE", HELD: "HELD", HOGGED: "HOGGED"}


# ---------------------------------------------------------------------------
# camera / video input
# ---------------------------------------------------------------------------
class LiveCamera(object):
    """Reads frames in a background thread and always hands out the newest one.

    YOLO on the Nano's CPU takes a few hundred ms per frame; without this the
    OpenCV buffer fills up and the app reacts to scenes that are seconds old.
    """

    def __init__(self, index, width, height):
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise SystemExit("Could not open camera {}. Did you pass --device /dev/video0 to docker run?".format(index))
        self.frame = None
        self.ok = True
        self.lock = threading.Lock()
        self.grabber = threading.Thread(target=self._run, name="grabber")
        self.grabber.daemon = True
        self.grabber.start()

    def _run(self):
        while self.ok:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            with self.lock:
                self.frame = f

    def read(self):
        for _ in range(200):
            with self.lock:
                f = self.frame
                self.frame = None
            if f is not None:
                return f
            time.sleep(0.01)
        return None

    def release(self):
        self.ok = False
        self.grabber.join(2.0)      # closing the camera while it is being read can crash OpenCV
        self.cap.release()


class VideoFile(object):
    """Replays a recorded clip; time comes from the clip, not the wall clock."""

    def __init__(self, path, stride):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit("Could not open video {}".format(path))
        self.src_fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.stride = stride or max(1, int(round(self.src_fps / 5.0)))
        self.idx = -1

    def read(self):
        f = None
        for _ in range(self.stride):
            ok, f = self.cap.read()
            if not ok:
                return None
            self.idx += 1
        return f

    def t(self):
        return self.idx / self.src_fps

    def release(self):
        self.cap.release()


# ---------------------------------------------------------------------------
# detector
# ---------------------------------------------------------------------------
def find_weights(name):
    for d in (os.getcwd(), HERE, "/home/ultralytics", "/home/test"):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    return name  # ultralytics will try to download it


class Detector(object):
    def __init__(self, weights, imgsz, conf, device):
        from ultralytics import YOLO
        self.model = YOLO(find_weights(weights))
        names = self.model.names
        self.names = names if isinstance(names, dict) else dict(enumerate(names))
        wanted = set(PERSON_CLASSES) | set(ITEM_CLASSES)
        self.class_ids = [i for i, n in self.names.items() if n in wanted]
        self.imgsz = imgsz
        self.conf = conf
        if device == "auto":
            try:
                import torch
                device = "0" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        self.device = device

    def __call__(self, frame):
        h, w = frame.shape[:2]
        res = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, device=self.device,
                                 classes=self.class_ids, verbose=False)
        out = []
        if not res:
            return out
        b = res[0].boxes
        if b is None or len(b) == 0:
            return out
        xyxy = b.xyxy.cpu().numpy()
        confs = b.conf.cpu().numpy()
        clss = b.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
            out.append(Detection(self.names[int(k)], float(c),
                                 (x1 / w, y1 / h, x2 / w, y2 / h)))
        return out


# ---------------------------------------------------------------------------
# drawing
# ---------------------------------------------------------------------------
def _text(img, s, org, scale=0.5, color=(255, 255, 255), thick=1, bg=None):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(s, font, scale, thick)
    x, y = org
    if bg is not None:
        cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + base + 1), bg, -1)
    cv2.putText(img, s, (x, y), font, scale, color, thick, cv2.LINE_AA)
    return tw


def draw(frame, seats, dets, fps, infer_ms, limit_s, blink):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    for z in seats:
        x1, y1, x2, y2 = [int(v) for v in (z["rect"][0] * w, z["rect"][1] * h, z["rect"][2] * w, z["rect"][3] * h)]
        c = COL[z["state"]]
        if z["state"] == HELD or (z["state"] == HOGGED and blink):
            cv2.rectangle(overlay, (x1, y1), (x2, y2), c, -1)
    frame[:] = cv2.addWeighted(overlay, 0.22, frame, 0.78, 0)

    for d in dets:
        x1, y1, x2, y2 = [int(v) for v in (d.box[0] * w, d.box[1] * h, d.box[2] * w, d.box[3] * h)]
        col = (230, 230, 230) if d.cls == "person" else (90, 220, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 1)
        _text(frame, "{} {:.0f}%".format(d.cls, 100 * d.conf), (x1 + 2, max(y1 - 4, 12)), 0.4, (20, 20, 20), 1, col)

    for z in seats:
        x1, y1, x2, y2 = [int(v) for v in (z["rect"][0] * w, z["rect"][1] * h, z["rect"][2] * w, z["rect"][3] * h)]
        c = COL[z["state"]]
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 3 if z["state"] == HOGGED else 2)
        tag = "{}  {}".format(z["name"], LABEL[z["state"]])
        if z["state"] in (HELD, HOGGED):
            tag += "  {}".format(fmt_secs(z["held_for_s"]))
        _text(frame, tag, (x1 + 6, y1 + 20), 0.55, (255, 255, 255), 1, c)
        if z["state"] == HELD:
            frac = min(z["held_for_s"] / max(limit_s, 1e-6), 1.0)
            cv2.rectangle(frame, (x1 + 6, y1 + 30), (x2 - 6, y1 + 36), (60, 60, 60), -1)
            cv2.rectangle(frame, (x1 + 6, y1 + 30), (x1 + 6 + int((x2 - x1 - 12) * frac), y1 + 36), c, -1)

    cv2.rectangle(frame, (0, 0), (w, 24), (21, 17, 15), -1)
    n_free = sum(1 for z in seats if z["state"] == FREE)
    n_hog = sum(1 for z in seats if z["state"] == HOGGED)
    _text(frame, "JAGAH  seat monitor", (8, 17), 0.5, (255, 255, 255), 1)
    right = "free {}/{}   hogged {}   {:.1f} fps   {:.0f} ms".format(n_free, len(seats), n_hog, fps, infer_ms)
    (tw, _), _ = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    _text(frame, right, (w - tw - 8, 17), 0.45, (200, 205, 215), 1)
    return frame


# ---------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------
class RunLog(object):
    def __init__(self, root):
        os.makedirs(root, exist_ok=True)
        self.dir = tempfile.mkdtemp(prefix=time.strftime("%Y%m%d_%H%M%S_"), dir=root)
        os.makedirs(os.path.join(self.dir, "snapshots"))
        self.ev_f = open(os.path.join(self.dir, "events.csv"), "w", newline="")
        self.ev = csv.writer(self.ev_f)
        self.ev.writerow(["t_s", "clock", "zone", "kind", "text"])
        self.tl_f = open(os.path.join(self.dir, "timeline.csv"), "w", newline="")
        self.tl = csv.writer(self.tl_f)
        self.tl.writerow(["t_s", "zone", "state"])
        self.next_tl = 0.0
        self.previous_seats = None
        self.snaps = 0

    def event(self, e):
        self.ev.writerow([e["t"], time.strftime("%Y-%m-%d %H:%M:%S"), e["zone"], e["kind"], e["text"]])
        self.ev_f.flush()

    def timeline(self, t, seats):
        while t >= self.next_tl:
            observation = (self.previous_seats or seats) if self.next_tl < t else seats
            for z in observation:
                self.tl.writerow([round(self.next_tl, 1), z["name"], z["state"]])
            self.next_tl += 1.0
        self.previous_seats = seats
        self.tl_f.flush()

    def snapshot(self, frame, label):
        if self.snaps >= 60:
            return
        self.snaps += 1
        safe = "".join(ch if ch.isalnum() else "_" for ch in label)
        cv2.imwrite(os.path.join(self.dir, "snapshots", "{:02d}_{}.jpg".format(self.snaps, safe)), frame)

    def close(self, summary):
        with open(os.path.join(self.dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        self.ev_f.close()
        self.tl_f.close()


def load_zones(path):
    """The seats to watch. A mistyped file name or a rectangle in pixels stops the app with a plain
    message; otherwise it would quietly watch the wrong place."""
    if path == ZONES_FILE and not os.path.isfile(path):
        return DEFAULT_ZONES
    try:
        with open(path) as f:
            data = json.load(f)
        zones = [{"name": str(z["name"]), "rect": [float(v) for v in z["rect"]]}
                 for z in (data["zones"] if isinstance(data, dict) else data)]
    except (IOError, OSError):
        raise SystemExit("Could not open the zones file {}".format(path))
    except (ValueError, KeyError, TypeError) as e:
        raise SystemExit("{} is not a zones file like jagah/zones.json ({}: {})".format(path, type(e).__name__, e))
    if not zones:
        raise SystemExit("{} has no seats in it".format(path))
    for z in zones:
        r = z["rect"]
        if len(r) != 4 or not (0 <= r[0] < r[2] <= 1 and 0 <= r[1] < r[3] <= 1):
            raise SystemExit("{}: the rect of {} must be [left, top, right, bottom], as fractions of the "
                             "picture from 0 to 1".format(path, z["name"]))
    return zones


# ---------------------------------------------------------------------------
# main loop
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Jagah seat-hogging monitor")
    ap.add_argument("--source", default="0", help="camera index (0 = /dev/video0) or a video file")
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=320, help="YOLO input size in pixels")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--device", default="auto", help="auto, cpu or 0")
    ap.add_argument("--limit", type=float, default=20.0, help="seconds a seat may stay held before HOGGED (demo 20, real use 900+)")
    ap.add_argument("--zones", default=ZONES_FILE, help="file with the seat rectangles, see zones.json")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--out", default=None, help="run output folder (default /home/test/jagah_runs or ./runs)")
    ap.add_argument("--no-video", action="store_true", help="do not save the annotated mp4")
    ap.add_argument("--video-fps", type=float, default=5.0)
    ap.add_argument("--duration", type=float, default=0, help="stop after N seconds (0 = until Ctrl+C)")
    ap.add_argument("--stride", type=int, default=0, help="video files only: process every Nth frame")
    ap.add_argument("--show", action="store_true", help="also open a cv2 window (needs a monitor on the Jetson)")
    ap.add_argument("--status-every", type=float, default=5.0, help="print all seat states every N seconds")
    ap.add_argument("--countdown", type=int, default=0, help="seconds to prepare after camera warm-up")
    ap.add_argument("--demo-cues", action="store_true", help="print timed actions for the single-seat demonstration")
    args = ap.parse_args(argv)
    if args.duration < 0 or args.limit <= 0 or args.video_fps <= 0 or args.countdown < 0 or args.stride < 0:
        ap.error("duration, countdown and stride must be nonnegative, and limit and video FPS must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    out_root = args.out or ("/home/test/jagah_runs" if os.path.isdir("/home/test") else os.path.join(HERE, "runs"))
    zones = load_zones(args.zones)
    monitor = SeatMonitor(zones, limit_s=args.limit)
    print("[jagah] loading detector ...")
    det = Detector(args.weights, args.imgsz, args.conf, args.device)
    print("[jagah] device={} imgsz={} classes={}".format(det.device, args.imgsz, len(det.class_ids)))

    is_file = not args.source.isdigit()
    src = VideoFile(args.source, args.stride) if is_file else LiveCamera(int(args.source), args.width, args.height)

    log = RunLog(out_root)
    print("[jagah] writing run to", log.dir)
    cues = iter(((0, "Leave the chair empty."), (6, "Sit down and put the bag or bottle in view."),
                 (15, "Leave the frame with the item still in view."),
                 (40, "Return and sit down."), (49, "Take the item and leave the frame.")))
    next_cue = next(cues, None) if args.demo_cues else None
    next_status = 0.0
    writer = None
    written = 0
    frame_s = 0.0               # time from one processed frame to the next, smoothed
    last_done = None
    infer_ms = 0.0
    t0 = time.monotonic()
    first = True
    frames = 0
    infer_total = 0.0
    last_video_frame = None
    reached_duration = False
    try:
        if not is_file:
            preview = src.read()
            if preview is None:
                raise SystemExit("No camera frames received. Check the camera and its permissions.")
            det(preview)
            for seconds in range(args.countdown, 0, -1):
                print("Recording begins in {}...".format(seconds))
                time.sleep(1)
            print("Recording started.")
        t0 = time.monotonic()
        while True:
            frame = src.read()
            if frame is None:
                if not is_file:
                    print("[jagah] camera stopped delivering frames.")
                break
            t = src.t() if is_file else time.monotonic() - t0
            if args.duration and t >= args.duration:
                reached_duration = True
                break

            if next_cue and t >= next_cue[0]:
                print("[DEMO {:02d}s] {}".format(*next_cue))
                next_cue = next(cues, None)

            a = time.monotonic()
            dets = det(frame)
            done = time.monotonic()
            dt_inf = done - a
            infer_total += dt_inf
            frames += 1
            infer_ms = 0.8 * infer_ms + 0.2 * dt_inf * 1000 if frames > 1 else dt_inf * 1000
            step = done - (a if last_done is None else last_done)
            frame_s = 0.8 * frame_s + 0.2 * step if frames > 1 else step
            fps = 1.0 / max(frame_s, 1e-3)
            last_done = done

            events = monitor.update(t, dets)
            seats = monitor.snapshot(t)
            vis = draw(frame, seats, dets, fps, infer_ms, args.limit, blink=int(t * 2) % 2 == 0)

            if first:
                cv2.imwrite(os.path.join(log.dir, "frame0.jpg"), vis)
                first = False
            for e in events:
                print("[{:6.1f}s] {}{}".format(t, "ALERT  " if e["kind"] == "hogged" else "", e["text"]))
                log.event(e)
                if e["kind"] in ("hogged", "left_items", "returned"):
                    log.snapshot(vis, "{}_{}".format(e["kind"], e["zone"]))
            log.timeline(t, seats)
            if args.status_every and t >= next_status:
                print("[{:6.1f}s] {}   ({:.1f} fps, {:.0f} ms)".format(t, "  ".join(
                    "{}: {}{}".format(z["name"], LABEL[z["state"]],
                                      " {}".format(fmt_secs(z["held_for_s"])) if z["state"] in (HELD, HOGGED) else "")
                    for z in seats), fps, infer_ms))
                next_status = t + args.status_every

            if not args.no_video:
                if writer is None:
                    h, w = vis.shape[:2]
                    vfps = (src.src_fps / src.stride) if is_file else args.video_fps
                    writer = cv2.VideoWriter(os.path.join(log.dir, "jagah_run.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), vfps, (w, h))
                    if not writer.isOpened():
                        raise SystemExit("Could not open the MP4 video encoder.")
                if is_file:
                    writer.write(vis)
                else:
                    # Fill elapsed playback slots with the previous observation.
                    target = int(t * args.video_fps) + 1
                    if args.duration:
                        target = min(target, round(args.duration * args.video_fps))
                    while written < target:
                        writer.write(vis if written == target - 1 or last_video_frame is None
                                     else last_video_frame)
                        written += 1
                    last_video_frame = vis

            if args.show:
                cv2.imshow("jagah", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        print("\n[jagah] stopping")
    finally:
        src.release()
        if writer is not None:
            if not is_file and reached_duration and last_video_frame is not None:
                while written < round(args.duration * args.video_fps):
                    writer.write(last_video_frame)
                    written += 1
            writer.release()
        t_end = args.duration if reached_duration else (src.t() if is_file else time.monotonic() - t0)
        summary = {
            "duration_s": round(t_end, 1),
            "source_type": "file" if is_file else "live camera",
            "system": platform.system(),
            "architecture": platform.machine(),
            "frames": frames,
            "mean_infer_ms": round(1000 * infer_total / max(frames, 1), 1),
            "mean_fps": round(frames / max(time.monotonic() - t0, 1e-6), 2),
            "imgsz": args.imgsz,
            "device": det.device,
            "limit_s": args.limit,
            "seats": monitor.summary(),
        }
        log.close(summary)
        print(json.dumps(summary, indent=2))
        print("[jagah] saved to", log.dir)


if __name__ == "__main__":
    main()
