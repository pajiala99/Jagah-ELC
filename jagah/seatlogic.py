"""Seat state logic for Jagah.

Pure Python (no OpenCV, no torch) so it can be unit-tested on a laptop and
runs unchanged on the Jetson's Python 3.6 inside the l4t-pytorch container.

Each seat is a rectangular zone in the camera frame. Every frame we receive
the detector's boxes, decide whether a person and/or belongings are inside
each zone, and move the seat through four states:

    FREE    nobody there, nothing left on it
    IN_USE  a person is sitting there
    HELD    the person left but belongings stayed (timer running)
    HOGGED  HELD for longer than the limit -> alert

Detections flicker on a slow edge device, so presence is smoothed with
grace periods instead of being read off a single frame.
"""

FREE = "FREE"
IN_USE = "IN_USE"
HELD = "HELD"
HOGGED = "HOGGED"
STATES = (FREE, IN_USE, HELD, HOGGED)

PERSON_CLASSES = ("person",)
# COCO classes that count as "someone's stuff keeping a seat"
ITEM_CLASSES = (
    "backpack", "handbag", "suitcase", "book", "bottle", "laptop",
    "cell phone", "cup", "umbrella", "keyboard", "mouse",
)


def overlap_fraction(box, rect):
    """Fraction of `box` area that lies inside `rect`. Both are (x1, y1, x2, y2)."""
    bx1, by1, bx2, by2 = box
    rx1, ry1, rx2, ry2 = rect
    iw = min(bx2, rx2) - max(bx1, rx1)
    ih = min(by2, ry2) - max(by1, ry1)
    if iw <= 0 or ih <= 0:
        return 0.0
    area = max((bx2 - bx1) * (by2 - by1), 1e-9)
    return (iw * ih) / area


def fmt_secs(s):
    s = int(round(max(s, 0)))
    if s < 60:
        return "{}s".format(s)
    return "{}m{:02d}s".format(s // 60, s % 60)


class Detection(object):
    __slots__ = ("cls", "conf", "box")

    def __init__(self, cls, conf, box):
        self.cls = cls          # class name, e.g. "person"
        self.conf = conf        # 0..1
        self.box = box          # (x1, y1, x2, y2) normalised to 0..1


class Zone(object):
    def __init__(self, name, rect):
        self.name = name
        self.rect = tuple(float(v) for v in rect)   # normalised (x1, y1, x2, y2)
        self.reset(0.0)

    def reset(self, t):
        self.state = FREE
        self.state_since = t
        self.held_since = None
        self.person_last = None      # last time a person was seen in the zone
        self.person_streak = None    # start of the current run of sightings
        self.item_last = None
        self.items_seen = []         # item classes seen in the last frame
        self.totals = dict((s, 0.0) for s in STATES)
        self.hog_count = 0

    def to_dict(self, t, limit_s):
        held_for = (t - self.held_since) if self.held_since is not None else 0.0
        return {
            "name": self.name,
            "rect": list(self.rect),
            "state": self.state,
            "for_s": round(t - self.state_since, 1),
            "held_for_s": round(held_for, 1),
            "limit_s": limit_s,
            "items": self.items_seen,
            "hog_count": self.hog_count,
        }


class SeatMonitor(object):
    """Turns per-frame detections into seat states and events."""

    def __init__(self, zones, limit_s=20.0, person_grace_s=2.0, item_grace_s=3.0,
                 person_confirm_s=1.0, person_overlap=0.35, item_overlap=0.5):
        self.limit_s = float(limit_s)
        self.person_grace_s = person_grace_s
        self.item_grace_s = item_grace_s
        self.person_confirm_s = person_confirm_s
        self.person_overlap = person_overlap
        self.item_overlap = item_overlap
        self.zones = []
        self.set_zones(zones, 0.0)
        self.last_t = None

    # -- configuration ---------------------------------------------------
    def set_zones(self, zones, t):
        """zones: list of dicts {"name": str, "rect": [x1, y1, x2, y2]} (normalised)."""
        self.zones = [Zone(z["name"], z["rect"]) for z in zones]
        for z in self.zones:
            z.reset(t)

    def zone_dicts(self):
        return [{"name": z.name, "rect": list(z.rect)} for z in self.zones]

    # -- per-frame update -------------------------------------------------
    def update(self, t, detections):
        """Feed one frame's detections at time t (seconds). Returns a list of events."""
        dt = 0.0 if self.last_t is None else max(t - self.last_t, 0.0)
        self.last_t = t
        events = []
        for z in self.zones:
            z.totals[z.state] += dt
            person_now = False
            items_now = []
            for d in detections:
                if d.cls in PERSON_CLASSES and overlap_fraction(d.box, z.rect) >= self.person_overlap:
                    person_now = True
                elif d.cls in ITEM_CLASSES and overlap_fraction(d.box, z.rect) >= self.item_overlap:
                    items_now.append(d.cls)
            z.items_seen = sorted(set(items_now))

            if person_now:
                if z.person_last is None or t - z.person_last > self.person_grace_s:
                    z.person_streak = t
                z.person_last = t
            if items_now:
                z.item_last = t

            person_recent = z.person_last is not None and t - z.person_last <= self.person_grace_s
            person_present = person_recent and z.person_last - z.person_streak >= self.person_confirm_s
            items_present = z.item_last is not None and t - z.item_last <= self.item_grace_s
            events.extend(self._step(z, t, person_present, items_present, person_recent))
        return events

    def _move(self, z, t, new_state):
        z.state = new_state
        z.state_since = t

    def _ev(self, t, z, kind, text):
        return {"t": round(t, 2), "zone": z.name, "kind": kind, "text": text}

    def _step(self, z, t, person, items, person_recent=False):
        ev = []
        s = z.state
        if person:
            if s in (HELD, HOGGED):
                away = t - z.held_since
                ev.append(self._ev(t, z, "returned",
                                   "{}: someone is back after {}".format(z.name, fmt_secs(away))))
                z.held_since = None
            elif s == FREE:
                ev.append(self._ev(t, z, "occupied", "{}: occupied".format(z.name)))
            if s != IN_USE:
                self._move(z, t, IN_USE)
            return ev

        # nobody in the seat
        if s == IN_USE:
            if items:
                z.held_since = z.person_last if z.person_last is not None else t
                self._move(z, t, HELD)
                ev.append(self._ev(t, z, "left_items",
                                   "{}: left, belongings still there ({})".format(
                                       z.name, ", ".join(z.items_seen) or "items")))
            else:
                self._move(z, t, FREE)
                ev.append(self._ev(t, z, "vacated", "{}: vacated".format(z.name)))
        elif s == FREE:
            # wait while a not-yet-confirmed person is around: they may be sitting down
            if items and not person_recent:
                # belongings appeared with no confirmed sitter: someone dropped a bag and walked off
                z.held_since = t
                self._move(z, t, HELD)
                ev.append(self._ev(t, z, "left_items",
                                   "{}: belongings placed, nobody seated ({})".format(
                                       z.name, ", ".join(z.items_seen) or "items")))
        elif s in (HELD, HOGGED):
            if not items:
                self._move(z, t, FREE)
                z.held_since = None
                ev.append(self._ev(t, z, "cleared", "{}: belongings removed, seat free".format(z.name)))
            elif s == HELD and t - z.held_since >= self.limit_s:
                self._move(z, t, HOGGED)
                z.hog_count += 1
                ev.append(self._ev(t, z, "hogged",
                                   "{} has been held for {} with nobody there".format(
                                       z.name, fmt_secs(t - z.held_since))))
        return ev

    # -- reporting -------------------------------------------------------
    def snapshot(self, t):
        return [z.to_dict(t, self.limit_s) for z in self.zones]

    def summary(self):
        out = []
        for z in self.zones:
            total = sum(z.totals.values()) or 1e-9
            out.append({
                "name": z.name,
                "seconds": dict((k, round(v, 1)) for k, v in z.totals.items()),
                "in_use_pct": round(100.0 * z.totals[IN_USE] / total, 1),
                "held_pct": round(100.0 * (z.totals[HELD] + z.totals[HOGGED]) / total, 1),
                "hog_alerts": z.hog_count,
            })
        return out
