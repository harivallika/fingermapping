"""Hand gesture detection from MediaPipe's 21 hand landmarks."""

from enum import Enum
import math

WRIST = 0
THUMB_TIP, THUMB_IP = 4, 3
INDEX_TIP, INDEX_PIP = 8, 6
MIDDLE_TIP, MIDDLE_PIP = 12, 10
RING_TIP, RING_PIP = 16, 14
PINKY_TIP, PINKY_PIP = 20, 18


class Gesture(str, Enum):
    FIST = "fist"
    PEACE = "peace"
    INDEX = "index"
    OPEN = "open"
    NONE = "none"


LABELS = {
    Gesture.FIST: "Fist — Dither",
    Gesture.PEACE: "Peace — VHS",
    Gesture.INDEX: "Point — Spotlight",
    Gesture.OPEN: "Open — Ripple",
    Gesture.NONE: "No gesture",
}


def _dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def _finger_extended(lm, tip, pip):
    return _dist(lm[tip], lm[WRIST]) > _dist(lm[pip], lm[WRIST]) * 1.03


def _thumb_extended(lm):
    return _dist(lm[THUMB_TIP], lm[WRIST]) > _dist(lm[THUMB_IP], lm[WRIST]) * 1.03


def detect_gesture(lm):
    index = _finger_extended(lm, INDEX_TIP, INDEX_PIP)
    middle = _finger_extended(lm, MIDDLE_TIP, MIDDLE_PIP)
    ring = _finger_extended(lm, RING_TIP, RING_PIP)
    pinky = _finger_extended(lm, PINKY_TIP, PINKY_PIP)

    if not any((index, middle, ring, pinky)):
        return Gesture.FIST
    if index and middle and not ring and not pinky:
        return Gesture.PEACE
    if index and not middle and not ring and not pinky:
        return Gesture.INDEX
    if index and middle and ring and pinky:
        return Gesture.OPEN
    return Gesture.NONE


def landmark_xy(lm, idx, width, height):
    return int(lm[idx].x * width), int(lm[idx].y * height)


class GestureSmoother:
    """Require a gesture to hold for several frames before switching."""

    def __init__(self, hold_frames=4):
        self.hold_frames = hold_frames
        self.current = Gesture.NONE
        self._candidate = Gesture.NONE
        self._count = 0

    def update(self, raw: Gesture) -> Gesture:
        if raw == self._candidate:
            self._count += 1
        else:
            self._candidate = raw
            self._count = 1
        if self._count >= self.hold_frames:
            self.current = self._candidate
        return self.current
