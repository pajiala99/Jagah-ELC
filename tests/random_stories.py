"""How often does the seat logic tell the right story when the detector is unreliable?

Makes up random visits to one seat (people walk past, sit down, go for a while and leave their
bag, come back, leave with it) for which the right events are known. Then it hides some of the
people and bags from the seat logic, shows a bag that isn't there now and then, and compares.

    python3 tests/random_stories.py
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "jagah"))

from seatlogic import Detection, SeatMonitor  # noqa: E402

SEAT = {"name": "Seat A", "rect": [0.0, 0.3, 0.5, 1.0]}
PERSON = Detection("person", 0.9, (0.10, 0.25, 0.40, 0.95))
BAG = Detection("backpack", 0.8, (0.20, 0.70, 0.30, 0.90))
LIMIT = 20.0


def story(rnd):
    """Returns the scenes, as (seconds, person there, bag there), and the events they should give."""
    scenes, events = [(rnd.uniform(4, 8), False, False)], []
    for _ in range(rnd.randint(1, 4)):
        if rnd.random() < 0.3:                      # someone walks past, perhaps carrying a bag
            scenes += [(rnd.uniform(0.2, 0.8), True, rnd.random() < 0.6), (rnd.uniform(5, 9), False, False)]
            continue
        bag = rnd.random() < 0.75
        scenes.append((rnd.uniform(5, 15), True, bag))
        events.append("occupied")
        cleared = False
        while bag and not cleared and rnd.random() < 0.5:       # goes for a while, the bag stays
            away = rnd.choice([rnd.uniform(5, 16), rnd.uniform(23, 35)])
            scenes.append((away, False, True))
            events += ["left_items", "hogged"] if away > LIMIT else ["left_items"]
            cleared = rnd.random() < 0.3
            if cleared:                             # someone takes the bag away
                scenes.append((rnd.uniform(5, 9), False, False))
                events.append("cleared")
            else:
                scenes.append((rnd.uniform(5, 15), True, True))
                events.append("returned")
        if not cleared:                             # leaves with the bag, which is in view a moment longer
            scenes += [(rnd.uniform(0, 0.6), False, bag), (rnd.uniform(5, 9), False, False)]
            events.append("vacated")
    return scenes, events


def told(scenes, fps, person_seen, bag_seen, wrong_bag, rnd):
    """The events the seat logic gives when each object is only detected with some probability."""
    monitor, t, events = SeatMonitor([SEAT], limit_s=LIMIT), 0.0, []
    for seconds, person, bag in scenes:
        for _ in range(int(round(seconds * fps))):
            detections = [PERSON] if person and rnd.random() < person_seen else []
            if rnd.random() < (bag_seen if bag else wrong_bag):
                detections.append(BAG)
            events += [e["kind"] for e in monitor.update(t, detections)]
            t += 1.0 / fps
    return events


def main(n=3000):
    print("{} random stories each{:>38}".format(n, "told wrong"))
    for label, fps, person_seen, bag_seen, wrong_bag in (
            ("every object seen, 10 frames a second", 10, 1.0, 1.0, 0.0),
            ("10 a second, 5% of people and 30% of bags missed", 10, 0.95, 0.7, 0.001),
            ("3 a second, 5% of people and 30% of bags missed", 3, 0.95, 0.7, 0.002),
            ("3 a second, 10% of people and 50% of bags missed", 3, 0.90, 0.5, 0.002)):
        wrong = 0
        for i in range(n):
            scenes, events = story(random.Random(i))
            wrong += told(scenes, fps, person_seen, bag_seen, wrong_bag, random.Random(-i - 1)) != events
        print("  {:<52}{:>5.1f}%".format(label, 100.0 * wrong / n))


if __name__ == "__main__":
    main()
