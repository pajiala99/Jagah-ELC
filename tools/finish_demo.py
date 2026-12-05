"""Build the report and copy the verified, real Mac recording into the upload folder."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]


def duration(path):
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        readable, _ = cap.read()
        return cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps if readable and fps > 0 else 0
    finally:
        cap.release()


def main():
    run = Path(sys.argv[1]).resolve()
    data = json.loads((run / "summary.json").read_text())
    video = run / "jagah_run.mp4"
    if data["source_type"] != "live camera" or data["system"] != "Darwin":
        sys.exit("Select a live Mac camera recording.")
    if abs(duration(video) - 60) > 0.5:
        sys.exit("The recording is incomplete. Rerun the launcher for a full minute.")
    with (run / "events.csv").open() as stream:
        events = list(csv.DictReader(stream))
    if not any(row["kind"] == "left_items" for row in events):
        sys.exit("The recording did not demonstrate an item holding a seat.")
    output = ROOT / "Upload"
    output.mkdir(exist_ok=True)
    if not shutil.which("tectonic"):
        sys.exit("The demo is saved at {}. Install Tectonic to build the measured report.".format(video))
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        converted = run / "demo_h264.mp4"
        result = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(video),
                                 "-c:v", "libx264", "-pix_fmt", "yuv420p", str(converted)])
        if result.returncode == 0 and abs(duration(converted) - 60) <= 0.5:
            video = converted

    subprocess.run([sys.executable, str(ROOT / "tools/report_assets.py"), str(run),
                    "MacBook Air webcam (macOS, CPU)"], check=True)
    shutil.copyfile(ROOT / "report/report.pdf", output / "Jagah_Report_1024030119.pdf")
    shutil.copyfile(video, output / "Jagah_Demo_1024030119.mp4")
    print("The report and verified 60-second Mac demo are in {}.".format(output))


if __name__ == "__main__":
    main()
