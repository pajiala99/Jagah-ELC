# Jagah: who is really using that library seat?

[![tests](https://github.com/pajiala99/Jagah-ELC/actions/workflows/tests.yml/badge.svg)](https://github.com/pajiala99/Jagah-ELC/actions/workflows/tests.yml)

A camera app that spots seat hogging: a bag or a bottle keeps a library chair "taken" long after its owner has left. Jagah watches seat zones in the camera frame with the YOLOv8n detector and moves each seat through four states, raising an alert when a seat has been held by belongings alone for too long.

<p align="center"><img src="docs/seat-held.jpg" alt="An empty chair with a bottle on its armrest. Jagah has marked the seat HELD and started a timer." width="450"></p>
<p align="center"><sub>The owner has left, the bottle hasn't. The seat is HELD and the timer has started.</sub></p>

Individual assignment for the ELC activity E5CO-2627 (Engineering Learning Center, Thapar Institute), built for the course's Jetson Nano pipeline: the l4t-pytorch r32.7.1 container, Python 3.6 and ultralytics 8.0.20.

```mermaid
stateDiagram-v2
    [*] --> FREE
    FREE --> IN_USE: a person sits in the zone
    IN_USE --> HELD: the person leaves, belongings stay
    IN_USE --> FREE: the person leaves with everything
    HELD --> IN_USE: someone comes back
    HELD --> HOGGED: held longer than the limit (alert)
    HOGGED --> IN_USE: someone comes back
    HELD --> FREE: the belongings are taken away
    HOGGED --> FREE: the belongings are taken away
```

## How it decides

- **Zones, not pixels.** Each seat is a rectangle in `jagah/zones.json`. A person counts for a seat when at least 35% of their box lies inside its zone and they stay for a second; a bag or bottle counts at 50%. One person counts for one seat, so leaning over doesn't take the neighbour's.
- **People and belongings.** `person` makes a seat in use; backpacks, handbags, bottles, laptops, books, phones, cups, umbrellas and similar COCO classes count as someone's things. They hold a seat only after a second on their own, so leaving with your bag on your back frees the seat.
- **Built for a slow, flickering detector.** Presence is smoothed with grace periods, so one missed frame on the Jetson doesn't free a seat, and a passer-by walking through a held zone doesn't reset its timer.
- **The logic is plain Python** (`jagah/seatlogic.py`, no OpenCV or torch), so it runs unchanged on the Jetson's Python 3.6 and is unit-tested on a laptop.

## A recorded run

One 60-second take on a MacBook Air webcam (CPU, 320 px input):

| Measured | Result |
|---|---|
| Frames processed | 1,777 (29.6 per second) |
| Detector time | 15.1 ms per frame |
| Events | occupied at 8.7 s, left with a bottle on the seat at 24.2 s, back after 10 s at 32.4 s, vacated at 44.2 s |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/timeline-dark.png">
  <img src="docs/timeline-light.png" alt="The seat over the 60 seconds: free for 9, in use until 25, held until 33, in use until 45, then free">
</picture>

In this take the person came back before the 20-second demo limit, so the seat went HELD and back to IN USE without a HOGGED alert. The full cycle, HOGGED included, is covered by the tests. The run was recorded on the Mac; [docs/running.md](docs/running.md) has the steps for recording one and the commands for the Jetson.

## Run it

```bash
pip install ultralytics opencv-python matplotlib
python jagah/jagah.py --source 0 --duration 60 --limit 20
```

Each run writes an annotated MP4, an event log, a seat timeline and snapshots. `--limit` is the seconds a seat may stay held before it counts as hogged: 20 for a demo, 900 or more in a real library. `--source` also takes a video file.

It runs on the course's ultralytics 8.0.20 and on 8.4.254. The [report](report/report.pdf) has the design, the implementation, the tests and the limits.

## Tests

```bash
python -m pytest -q tests
```

8 tests: the full hogging cycle, a seat cleared before the limit, a bag dropped on an empty seat, detector flicker, a passer-by during a hold, two seats at once and the summary percentages.

`python tests/random_stories.py` plays random visits with a known outcome through an unreliable made-up detector and compares every event. Of 3,000 stories, with 5% of the people and 30% of the bags missed, it tells about 0.3% wrong; with half of the bags missed, 5%.

---

[Hardik Pajiala](https://pajiala99.github.io) · [LinkedIn](https://linkedin.com/in/hardik-pajiala) · [GitHub](https://github.com/pajiala99)
