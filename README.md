# Gesture Filter Cam

Fullscreen webcam app using **MediaPipe Hands** (21 landmarks) to detect hand gestures and apply a matching visual filter.

| Gesture | Filter |
| --- | --- |
| Fist | Dither |
| Peace sign (index + middle) | VHS + chromatic aberration |
| Index finger point | Spotlight on fingertip |
| Open hand | Water ripple from palm |

## Setup

```bash
pip install -r requirements.txt
```

Download the model if missing:

```bash
curl -L -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

## Run

```bash
python track_finger.py
```

- Webcam opens **fullscreen** (mirrored).
- Hold a gesture steady for a moment — filters debounce to reduce flicker.
- **Q** or **Esc** to quit.
