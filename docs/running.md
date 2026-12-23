# Running Jagah

## Record a take on a Mac

1. Create the environment once, in this repository's folder:

   ```bash
   python3 -m venv .venv
   .venv/bin/pip install ultralytics opencv-python matplotlib
   ```

2. Put one chair in front of the webcam, with a backpack or a bottle in reach. Keep the chair, the person and the item
   near the middle of the frame. The item has to stay visible when the person walks away.
3. Double-click `Record-Mac-Demo.command`, or run it in a terminal. macOS asks for camera access the first time.
4. Follow the prompts. A take lasts one minute:

   | Time | Do this | The seat shows |
   |---|---|---|
   | 0–6 s | Leave the chair empty | FREE |
   | 6–15 s | Sit down, with the bag or bottle in view | IN USE, after a second |
   | 15–40 s | Walk out of the frame and leave the item | HELD, then HOGGED at about 35–38 s |
   | 40–49 s | Come back and sit down | IN USE |
   | 49–60 s | Take the item and walk out of the frame | FREE, after a short delay |

Every take keeps its annotated video, event log, timeline and snapshots in `runs/`. With
[Tectonic](https://tectonic-typesetting.github.io) installed, the launcher also rebuilds the report from it.

If a step doesn't register, add light, stand the bag upright, or move the chair and the item closer to the middle.

## Run it on the Jetson Nano

1. Connect a USB webcam and log in to the Jetson over SSH. On the USB cable its address is usually `192.168.55.1`.
2. Check that the course's own `mytest.py` works in the lab's Docker container first
   ([course repository](https://github.com/jhilikb/ELC)). The webcam has to be mapped as `/dev/video0`, and the course's
   test folder mounted at `/home/test`.
3. Copy the `jagah` folder into `/home/nvidia/Desktop/ELC/test/` on the Jetson, then run this in the container:

   ```bash
   cd /home/ultralytics
   export PYTHONIOENCODING=utf-8
   python3 /home/test/jagah/jagah.py --source 0 --device cpu --zones /home/test/jagah/mac_zone.json \
     --duration 60 --limit 20 --video-fps 10 --countdown 8 --demo-cues
   ```

Each run is saved in `jagah_runs/`, inside the same test folder.
