# Jagah demo and submission

Hardik Pajiala · 1024030119 · 3C14 · Individual work

Jagah watches a chair and shows **FREE → IN USE → HELD → HOGGED → IN USE → FREE**. It uses the course's YOLOv8n detector with a timer and camera zones. The Mac recording is a live functional demo on macOS. Ask the course instructor whether it can be accepted as a substitute for a Jetson run.

## Record on the Mac

1. Place one chair directly in front of the Mac webcam. Put a backpack or water bottle within reach. Keep the chair, your torso when seated, and the item visible around the centre of the camera frame. The item should stay visible when you walk away.
2. Double-click **Record-Mac-Demo.command**. If Finder blocks it, open Terminal and run:

   ```bash
   bash ~/Desktop/ELC-Assignment-Jagah/Record-Mac-Demo.command
   ```

   Allow camera access for Terminal if macOS prompts. If the camera permission was previously denied, enable Terminal under **System Settings → Privacy & Security → Camera** and reopen Terminal. The launcher uses the Python environment already present in the existing Desktop ELC-Jetson folder.
3. When Terminal says **Recording started**, follow its prompts. Leave the live window open until the take finishes.

   | Time | Action | Expected screen |
   |---|---|---|
   | 0–6 s | Leave the chair empty | FREE |
   | 6–15 s | Sit and place your backpack or bottle in view | IN USE after a brief confirmation |
   | 15–40 s | Walk fully out of frame and leave the item in place | HELD, then HOGGED around 35–38 s |
   | 40–49 s | Return and sit down | IN USE |
   | 49–60 s | Pick up the item and walk out of frame | FREE after a brief delay |

4. If the launcher reports a missing transition, review the run video in the printed folder and retry. Keep the backpack upright, use better lighting, or move the chair and item closer to the middle.
5. After a successful run, open the two files in **Upload** and check the report and video. The report incorporates only observations from the recorded Mac run and identifies the platform. On LMS, check **Add submission**, since the visible due date was 4 December 2026. Upload the PDF and one-minute MP4 if your instructor accepts the Mac demonstration and LMS still accepts the upload.

If the existing Python environment is missing, create one inside this folder using Python 3.11, install `ultralytics opencv-python matplotlib`, then update the `runtime` line of the launcher to `.venv/bin/python`. The report builds with `tectonic` at `/opt/homebrew/bin/tectonic`.

## Run on the Jetson if you obtain the kit

1. Connect a USB webcam and the Jetson. SSH from your Mac using the kit's assigned address and credentials. In a configured course kit, the USB network address is typically `192.168.55.1`.
2. Verify the course baseline `mytest.py` using the lab Docker environment. For a clean setup, follow [the course repository](https://github.com/jhilikb/ELC) and ELC.pdf, Experiment 3. The USB webcam must be mapped as `/dev/video0`, and the course test directory must be mounted to `/home/test`.
3. Copy the `jagah` directory into `/home/nvidia/Desktop/ELC/test/` on the Jetson. Inside the container, run this headless command:

   ```bash
   cd /home/ultralytics
   export PYTHONIOENCODING=utf-8
   python3 /home/test/jagah/jagah.py --source 0 --device cpu --zones /home/test/jagah/mac_zone.json --duration 60 --limit 20 --video-fps 10 --countdown 8 --demo-cues
   ```

4. Copy the generated run directory with the MP4, summary, events, timeline and snapshots from the Jetson's mounted `jagah_runs` directory. The Mac-only launcher is for the fallback. Share the Jetson run directory here so the platform wording and report evidence can be updated for that actual run.
