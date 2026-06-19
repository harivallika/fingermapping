"""Visual filters mapped to hand gestures."""

import cv2
import numpy as np

from gestures import Gesture

_BAYER = np.array(
    [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
    dtype=np.float32,
) / 16.0


def apply_dither(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    tiled = np.tile(_BAYER, (h // 4 + 1, w // 4 + 1))[:h, :w]
    levels = 5
    dithered = np.floor(gray / 255.0 * (levels - 1) + tiled) / (levels - 1) * 255.0
    dithered = np.clip(dithered, 0, 255).astype(np.uint8)
    # Slight posterized color tint
    color = cv2.applyColorMap(dithered, cv2.COLORMAP_BONE)
    return cv2.addWeighted(color, 0.85, frame, 0.15, 0)


def apply_vhs(frame: np.ndarray, t: float) -> np.ndarray:
    h, w = frame.shape[:2]
    offset = int(3 + 2 * np.sin(t * 2.5))

    b, g, r = cv2.split(frame)
    r_shift = np.roll(r, offset, axis=1)
    b_shift = np.roll(b, -offset, axis=1)
    out = cv2.merge([b_shift, g, r_shift]).astype(np.float32)

    scan = np.ones((h, w), dtype=np.float32)
    scan[::3, :] *= 0.82
    out *= scan[:, :, np.newaxis]

    noise = np.random.randint(0, 30, (h, w, 3), dtype=np.int16)
    out = np.clip(out + noise, 0, 255).astype(np.uint8)

    # Horizontal tracking tear
    tear_y = int((np.sin(t * 1.7) * 0.5 + 0.5) * (h - 20))
    if tear_y > 0:
        out[tear_y : tear_y + 6] = np.roll(out[tear_y : tear_y + 6], 18, axis=1)

    # Soft vignette
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = w / 2, h / 2
    vignette = 1.0 - 0.35 * ((xx - cx) ** 2 / (cx**2) + (yy - cy) ** 2 / (cy**2))
    vignette = np.clip(vignette, 0.55, 1.0)
    out = (out.astype(np.float32) * vignette[:, :, np.newaxis]).astype(np.uint8)
    return out


def apply_spotlight(frame: np.ndarray, center, radius=220) -> np.ndarray:
    h, w = frame.shape[:2]
    cx, cy = center if center else (w // 2, h // 2)

    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    falloff = np.clip(1.0 - (dist / radius) ** 1.8, 0.0, 1.0)
    falloff = falloff**0.6
    min_brightness = 0.12
    mask = min_brightness + (1.0 - min_brightness) * falloff

    dark = (frame.astype(np.float32) * 0.18).astype(np.uint8)
    lit = frame.astype(np.float32)
    out = lit * mask[:, :, np.newaxis] + dark.astype(np.float32) * (1.0 - mask[:, :, np.newaxis])
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_ripple(frame: np.ndarray, t: float, center) -> np.ndarray:
    h, w = frame.shape[:2]
    cx, cy = center if center else (w // 2, h // 2)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    dist = np.sqrt(dx * dx + dy * dy)
    amp = 14.0 * np.sin(dist * 0.045 - t * 5.0)
    angle = np.arctan2(dy, dx)
    map_x = (xx + amp * np.cos(angle)).astype(np.float32)
    map_y = (yy + amp * np.sin(angle)).astype(np.float32)
    warped = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    shimmer = 0.04 * np.sin(dist * 0.08 + t * 3.0)
    out = warped.astype(np.float32)
    out[:, :, 0] *= 1.0 + shimmer
    out[:, :, 2] *= 1.0 - shimmer * 0.5
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_filter(
    frame: np.ndarray,
    gesture: Gesture,
    t: float,
    center=None,
) -> np.ndarray:
    if gesture == Gesture.FIST:
        return apply_dither(frame)
    if gesture == Gesture.PEACE:
        return apply_vhs(frame, t)
    if gesture == Gesture.INDEX:
        return apply_spotlight(frame, center)
    if gesture == Gesture.OPEN:
        return apply_ripple(frame, t, center)
    return frame
