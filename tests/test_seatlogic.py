"""Scenario tests for the seat state machine (no camera or model needed).

Run:  python3 tests/test_seatlogic.py   (or pytest)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "jagah"))

from seatlogic import FREE, HELD, HOGGED, IN_USE, Detection, SeatMonitor, overlap_fraction  # noqa: E402

SEAT_A = {"name": "Seat A", "rect": [0.0, 0.3, 0.5, 1.0]}
SEAT_B = {"name": "Seat B", "rect": [0.5, 0.3, 1.0, 1.0]}
PERSON_A = Detection("person", 0.9, (0.10, 0.25, 0.40, 0.95))
BAG_A = Detection("backpack", 0.8, (0.20, 0.70, 0.30, 0.90))
BOTTLE_B = Detection("bottle", 0.7, (0.70, 0.60, 0.74, 0.75))
WALKER = Detection("person", 0.9, (0.45, 0.1, 0.65, 0.9))   # straddles both seats


def run(monitor, script, fps=3.0):
    """script: list of (duration_s, detections). Returns all events."""
    events, t = [], 0.0
    for dur, dets in script:
        n = int(round(dur * fps))
        for _ in range(n):
            events += monitor.update(t, dets)
            t += 1.0 / fps
    return events, t


def kinds(events):
    return [e["kind"] for e in events]


def test_overlap():
    assert overlap_fraction((0, 0, 1, 1), (0, 0, 1, 1)) == 1.0
    assert abs(overlap_fraction((0, 0, 1, 1), (0.5, 0, 1, 1)) - 0.5) < 1e-9
    assert overlap_fraction((0, 0, 0.1, 0.1), (0.5, 0.5, 1, 1)) == 0.0


def test_full_hogging_cycle():
    m = SeatMonitor([SEAT_A], limit_s=10)
    ev, _ = run(m, [
        (5, [PERSON_A, BAG_A]),   # studying
        (14, [BAG_A]),            # goes for chai, bag stays
        (4, [PERSON_A, BAG_A]),   # comes back
        (3, [PERSON_A]),          # picks up bag
        (5, []),                  # leaves with everything
    ])
    assert kinds(ev) == ["occupied", "left_items", "hogged", "returned", "vacated"], kinds(ev)
    assert m.zones[0].state == FREE
    assert m.zones[0].hog_count == 1
    # someone who leaves with the bag on their back, in view until the end, leaves nothing behind
    for fps in (1.0, 3.0, 30.0):
        m = SeatMonitor([SEAT_A], limit_s=10)
        ev, _ = run(m, [(5, [PERSON_A, BAG_A]), (0.5, [BAG_A]), (8, [])], fps=fps)
        assert kinds(ev) == ["occupied", "vacated"], (fps, kinds(ev))


def test_held_cleared_before_limit_is_not_hogged():
    m = SeatMonitor([SEAT_A], limit_s=10)
    ev, _ = run(m, [(4, [PERSON_A, BAG_A]), (5, [BAG_A]), (5, [])])
    assert kinds(ev) == ["occupied", "left_items", "cleared"], kinds(ev)


def test_bag_dropped_on_empty_seat():
    m = SeatMonitor([SEAT_B], limit_s=6)
    ev, _ = run(m, [(2, []), (8, [BOTTLE_B])])
    assert kinds(ev) == ["left_items", "hogged"], kinds(ev)
    assert m.zones[0].state == HOGGED
    # but not when a bag is only carried past, or seen by mistake in a single frame
    for script in ([(2, []), (0.5, [PERSON_A, BAG_A]), (6, [])], [(3, []), (0.1, [BAG_A]), (6, [])]):
        m = SeatMonitor([SEAT_A], limit_s=6)
        ev, _ = run(m, script, fps=10.0)
        assert kinds(ev) == [], kinds(ev)


def test_flicker_does_not_break_presence():
    """Person missed for a frame or two (detector flicker) must not count as leaving."""
    m = SeatMonitor([SEAT_A], limit_s=10)
    script = []
    for _ in range(6):
        script += [(1.0, [PERSON_A, BAG_A]), (0.67, [BAG_A])]   # 2 of every 5 frames lost
    ev, _ = run(m, script)
    assert kinds(ev) == ["occupied"], kinds(ev)
    assert m.zones[0].state == IN_USE
    # the same on a computer that needs 2.5 s for every frame
    m = SeatMonitor([SEAT_A], limit_s=10)
    ev, _ = run(m, [(10, [PERSON_A, BAG_A]), (2.5, [BAG_A])] * 4, fps=0.4)
    assert kinds(ev) == ["occupied"], kinds(ev)


def test_passer_by_does_not_reset_hold_timer():
    """Someone walking past a held seat for half a second is not the owner coming back."""
    m = SeatMonitor([SEAT_A], limit_s=8)
    ev, _ = run(m, [(3, [PERSON_A, BAG_A]), (4, [BAG_A]), (0.5, [WALKER, BAG_A, PERSON_A]), (6, [BAG_A])])
    assert "returned" not in kinds(ev), kinds(ev)
    assert m.zones[0].state == HOGGED


def test_two_seats_independent():
    m = SeatMonitor([SEAT_A, SEAT_B], limit_s=5)
    ev, _ = run(m, [(3, [PERSON_A, BOTTLE_B]), (8, [PERSON_A, BOTTLE_B])])
    states = {z.name: z.state for z in m.zones}
    assert states == {"Seat A": IN_USE, "Seat B": HOGGED}, states
    # someone at A who leans over to B is not B's owner coming back
    leaning = Detection("person", 0.9, (0.28, 0.25, 0.74, 0.95))
    m = SeatMonitor([SEAT_A, SEAT_B], limit_s=60)
    ev, _ = run(m, [(4, [PERSON_A, BOTTLE_B]), (5, [leaning, BOTTLE_B]), (4, [PERSON_A, BOTTLE_B])])
    assert kinds(ev) == ["occupied", "left_items"], ev


def test_summary_percentages():
    m = SeatMonitor([SEAT_A], limit_s=100)
    run(m, [(10, [PERSON_A, BAG_A]), (10, [BAG_A])])
    s = m.summary()[0]
    assert 40 <= s["in_use_pct"] <= 60 and 35 <= s["held_pct"] <= 55, s
    assert m.zones[0].state == HELD


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print("ok  ", name)
    print("{} tests passed".format(n))
