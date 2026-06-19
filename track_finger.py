"""
Fullscreen webcam with MediaPipe hand tracking, gesture detection, and visual filters.

Gestures:
  fist        -> dither
  peace sign  -> VHS + chromatic aberration
  index point -> spotlight
  open hand   -> water ripple

Press Q or Esc to quit.
"""

from pathlib import Path
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from filters import apply_filter
from gestures import Gesture, GestureSmoother, LABELS, detect_gesture, landmark_xy

WINDOW_NAME = "Gesture Filter Cam"
INDEX_TIP = 8
WRIST = 0
MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"


def create_landmarker():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Missing model file: {MODEL_PATH}\n"
            "Download it from:\n"
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/1/hand_landmarker.task"
        )

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    return vision.HandLandmarker.create_from_options(options)


def draw_hud(frame, gesture: Gesture):
    label = LABELS[gesture]
    cv2.rectangle(frame, (8, 8), (520, 52), (0, 0, 0), -1)
    cv2.putText(
        frame,
        label,
        (16, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 255, 180),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Q / Esc = quit",
        (16, frame.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )


def main():
    landmarker = create_landmarker()
    smoother = GestureSmoother(hold_frames=4)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    print("Gesture filter cam running. Press Q or Esc to quit.")
    start_ms = int(time.time() * 1000)
    t0 = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            t = time.time() - t0

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(time.time() * 1000) - start_ms
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            raw_gesture = Gesture.NONE
            effect_center = (w // 2, h // 2)

            if result.hand_landmarks:
                lm = result.hand_landmarks[0]
                raw_gesture = detect_gesture(lm)

                if raw_gesture == Gesture.INDEX:
                    effect_center = landmark_xy(lm, INDEX_TIP, w, h)
                elif raw_gesture == Gesture.OPEN:
                    effect_center = landmark_xy(lm, WRIST, w, h)

            gesture = smoother.update(raw_gesture)
            filtered = apply_filter(frame, gesture, t, effect_center)
            draw_hud(filtered, gesture)

            cv2.imshow(WINDOW_NAME, filtered)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
    finally:
        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
