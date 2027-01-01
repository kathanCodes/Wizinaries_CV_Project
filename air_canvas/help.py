"""In-app help: a paged overlay explaining the gestures, the toolbar / keyboard and the system.

Opened automatically at start-up (unless ``--no-help``) and toggled with H. The gesture page adapts
to the active tracker, because each tracker supports a different input vocabulary:
landmark trackers (MediaPipe, synthetic) recognise six hand poses, the skin tracker counts
extended fingers, and the colour tracker only knows whether the marker is visible.
"""

from __future__ import annotations

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX

WHITE = (245, 245, 245)
MUTED = (175, 175, 175)
ACCENT = (0, 215, 255)  # amber (BGR)
PANEL = (28, 28, 28)
ICON_SKIN = (150, 190, 230)
ICON_EDGE = (60, 90, 130)

PAGES = ("Gestures", "Toolbar & keys", "About")

# finger states: (thumb, index, middle, ring, pinky)
_POSES = {
    "draw": (0, 1, 0, 0, 0),
    "hover": (0, 1, 1, 0, 0),
    "erase": (0, 1, 1, 1, 0),
    "palm": (1, 1, 1, 1, 1),
    "fist": (0, 0, 0, 0, 0),
}


# --------------------------------------------------------------------------- drawing helpers
def _text(img, s: str, org, scale=0.45, color=WHITE, thick=1, font=FONT) -> None:
    cv2.putText(img, s, (int(org[0]), int(org[1])), font, scale, color, thick, cv2.LINE_AA)


def _wrap(s: str, max_w: int, scale: float = 0.42) -> list[str]:
    """Greedy word wrap by rendered pixel width."""
    lines, cur = [], ""
    for word in s.split():
        trial = f"{cur} {word}".strip()
        if cv2.getTextSize(trial, FONT, scale, 1)[0][0] <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def _paragraph(img, s: str, x: int, y: int, max_w: int, scale=0.42, color=WHITE, lh=17) -> int:
    """Draw wrapped text, return the y below it."""
    for line in _wrap(s, max_w, scale):
        _text(img, line, (x, y), scale, color)
        y += lh
    return y


def draw_hand_icon(img, center, fingers=(0, 1, 0, 0, 0), pinch: bool = False, marker: bool = False) -> None:
    """A small schematic hand (palm + five fingers) showing which fingers are extended."""
    cx, cy = int(center[0]), int(center[1])
    palm_top, palm_bot = cy - 2, cy + 14
    cv2.rectangle(img, (cx - 11, palm_top), (cx + 11, palm_bot), ICON_SKIN, -1, cv2.LINE_AA)
    cv2.rectangle(img, (cx - 11, palm_top), (cx + 11, palm_bot), ICON_EDGE, 1, cv2.LINE_AA)
    xs = (-8, -3, 3, 8)  # index, middle, ring, pinky
    lengths = (17, 19, 17, 13)
    for i, (dx, ln) in enumerate(zip(xs, lengths, strict=False)):
        up = fingers[i + 1]
        if pinch and i == 0:
            continue
        tip_y = palm_top - (ln if up else 4)
        cv2.line(img, (cx + dx, palm_top + 2), (cx + dx, tip_y), ICON_EDGE, 6, cv2.LINE_AA)
        cv2.line(img, (cx + dx, palm_top + 2), (cx + dx, tip_y), ICON_SKIN, 4, cv2.LINE_AA)
    if pinch:  # thumb and index tips touch, forming a ring
        meet = (cx - 15, palm_top - 11)
        for a in ((cx - 8, palm_top + 2), (cx - 11, cy + 8)):
            cv2.line(img, a, meet, ICON_EDGE, 6, cv2.LINE_AA)
            cv2.line(img, a, meet, ICON_SKIN, 4, cv2.LINE_AA)
        cv2.circle(img, meet, 5, ACCENT, 1, cv2.LINE_AA)
        return
    thumb_end = (cx - 22, palm_top - 6) if fingers[0] else (cx - 15, cy + 2)
    cv2.line(img, (cx - 10, cy + 9), thumb_end, ICON_EDGE, 6, cv2.LINE_AA)
    cv2.line(img, (cx - 10, cy + 9), thumb_end, ICON_SKIN, 4, cv2.LINE_AA)
    if marker:  # coloured cap on the index fingertip
        cv2.circle(img, (cx - 8, palm_top - 18), 4, (200, 80, 20), -1, cv2.LINE_AA)


# --------------------------------------------------------------------------- page content
def _gesture_rows(tracker: str, pen_mode: str) -> tuple[str, list[tuple[dict, str, str]]]:
    """(intro, rows) where each row is (icon kwargs, title, description)."""
    if tracker == "color":
        intro = (
            "Colour-marker mode: wear a blue cap or sticker on your index fingertip. "
            "Gestures are not used - the marker itself is the pen."
        )
        rows = [
            (dict(fingers=_POSES["draw"], marker=True), "MARKER VISIBLE", "Pen down - the marker draws."),
            (dict(fingers=_POSES["fist"]), "MARKER HIDDEN", "Pen up - close your hand or cover the marker."),
            (
                dict(fingers=_POSES["draw"], marker=True),
                "MARKER ON TOOLBAR",
                "Hold still 0.4 s over a button to click it (never draws).",
            ),
        ]
        return intro, rows
    if tracker == "skin":
        intro = (
            "Bare-hand mode (skin colour + convex hull): the gesture is the NUMBER of extended "
            "fingers. Use a plain background and keep your face out of view."
        )
        rows = [
            (dict(fingers=_POSES["draw"]), "1 FINGER  - DRAW", "Pen down at the highest fingertip."),
            (dict(fingers=_POSES["hover"]), "2 FINGERS - HOVER", "Move the cursor / click toolbar buttons."),
            (dict(fingers=_POSES["erase"]), "3 FINGERS - ERASE", "Rub out strokes under the circle."),
            (dict(fingers=_POSES["palm"]), "4-5 FINGERS - CLEAR", "Hold 1 s to wipe the board (undoable)."),
            (dict(fingers=_POSES["fist"]), "FIST - STOP", "Lift the pen and end the stroke."),
        ]
        return intro, rows
    intro = "Hold one hand 40-80 cm from the camera, palm facing it. Each pose switches the tool:"
    pinch_draws = pen_mode == "pinch"
    rows = [
        (
            dict(fingers=_POSES["draw"]),
            "INDEX FINGER - " + ("CURSOR" if pinch_draws else "DRAW"),
            "Move the cursor (pinch mode)." if pinch_draws else "Pen down - draw with your index fingertip.",
        ),
        (
            dict(fingers=_POSES["hover"]),
            "TWO FINGERS - SELECT",
            "Move without drawing; hold 0.4 s on a button to click.",
        ),
        (dict(fingers=_POSES["erase"]), "THREE FINGERS - ERASE", "Rub out strokes under the eraser circle."),
        (dict(fingers=_POSES["palm"]), "OPEN PALM - CLEAR", "Hold 1 s to wipe the board (undo with Z)."),
        (dict(fingers=_POSES["fist"]), "FIST - STOP", "Lift the pen / end the current stroke."),
        (
            dict(pinch=True),
            "PINCH - " + ("DRAW" if pinch_draws else "OPTIONAL PEN"),
            "Pen down while thumb and index touch." if pinch_draws else "Press P to draw by pinching instead.",
        ),
    ]
    return intro, rows


_KEYS = [
    ("H", "help: next page / close"),
    ("Q / Esc", "quit (Esc closes help)"),
    ("1 - 6", "pen colour"),
    ("+ / -", "brush size"),
    ("E", "eraser tool on / off"),
    ("C", "clear the board"),
    ("Z / Y", "undo / redo"),
    ("S", "save PNG to output/"),
    ("V", "camera / whiteboard view"),
    ("D", "debug view (masks, timings)"),
    ("T", "switch tracker"),
    ("F", "switch smoothing filter"),
    ("P", "pen gesture: index / pinch"),
    ("B", "background subtraction (skin)"),
]

_TRACKER_NAMES = {
    "mediapipe": "MediaPipe hand landmarks (deep CNN)",
    "color": "colour marker (HSV thresholding)",
    "skin": "bare hand (YCrCb skin + convex hull)",
    "synthetic": "synthetic demo hand (scripted)",
}


# --------------------------------------------------------------------------- main entry point
def draw_help(img: np.ndarray, page: int, tracker: str, filt: str, gestures: str, pen_mode: str) -> None:
    """Draw help page ``page`` (0-based) in place over the current frame."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = 14, 14, w - 14, h - 14
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi.astype(np.float32) * 0.12 + np.array(PANEL, np.float32) * 0.88).astype(np.uint8)
    cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), ACCENT, 1, cv2.LINE_AA)
    pad = x0 + 18
    inner_w = x1 - pad - 18

    # header
    _text(img, "AIR CANVAS", (pad, y0 + 32), 0.8, ACCENT, 1, FONT_BOLD)
    _text(img, "draw in the air with your hand", (pad + 168, y0 + 31), 0.45, MUTED)
    tabs_x = x1 - 18
    for i in reversed(range(len(PAGES))):
        label = f"{i + 1}. {PAGES[i]}"
        tw = cv2.getTextSize(label, FONT, 0.38, 1)[0][0]
        tabs_x -= tw + 12
        _text(img, label, (tabs_x, y0 + 58), 0.38, ACCENT if i == page else MUTED)
    cv2.line(img, (pad, y0 + 66), (x1 - 18, y0 + 66), (80, 80, 80), 1)
    y = y0 + 88

    if page == 0:
        intro, rows = _gesture_rows(tracker, pen_mode)
        y = _paragraph(img, intro, pad, y, inner_w, 0.42, MUTED) + 6
        row_h = 46 if len(rows) <= 5 else 42
        for icon, title, desc in rows:
            draw_hand_icon(img, (pad + 26, y + 8), **icon)
            _text(img, title, (pad + 62, y + 4), 0.47, WHITE, 1, FONT_BOLD)
            _text(img, desc, (pad + 62, y + 22), 0.42, MUTED)
            y += row_h
        if tracker in ("mediapipe", "synthetic"):
            _paragraph(
                img,
                "Pointing at the toolbar never draws. A gesture must be stable for 4 frames.",
                pad,
                y + 2,
                inner_w,
                0.4,
                ACCENT,
            )
    elif page == 1:
        _text(img, "TOOLBAR (top of the window)", (pad, y), 0.47, WHITE, 1, FONT_BOLD)
        y = _paragraph(
            img,
            "Point at a button in SELECT mode (two fingers) and hold still: a yellow ring "
            "fills and the button clicks after 0.4 s.",
            pad,
            y + 20,
            inner_w,
            0.42,
            MUTED,
        )
        y = (
            _paragraph(
                img,
                "Colours | ERASE | 3 brush sizes | UNDO | REDO | CLEAR | SAVE | VIEW (camera / whiteboard)",
                pad,
                y + 2,
                inner_w,
                0.42,
                WHITE,
            )
            + 10
        )
        _text(img, "KEYBOARD", (pad, y), 0.47, WHITE, 1, FONT_BOLD)
        y += 22
        col_w = inner_w // 2
        for i, (key, what) in enumerate(_KEYS):
            cx = pad + (i % 2) * col_w
            cy = y + (i // 2) * 21
            _text(img, key, (cx, cy), 0.42, ACCENT, 1, FONT_BOLD)
            _text(img, what, (cx + 70, cy), 0.42, WHITE)
    else:
        y = (
            _paragraph(
                img,
                "Air Canvas is a real-time computer-vision whiteboard. Every camera frame goes through:",
                pad,
                y,
                inner_w,
                0.42,
                WHITE,
            )
            + 2
        )
        y = (
            _paragraph(
                img,
                "camera > preprocessing > hand detection > fingertip > gesture > smoothing > whiteboard",
                pad + 10,
                y,
                inner_w - 10,
                0.42,
                ACCENT,
            )
            + 8
        )
        facts = [
            ("Trackers (T)", "MediaPipe deep landmarks | colour marker | bare-hand skin + convex hull"),
            ("Filters (F)", "One Euro (default) | EMA | Kalman | none - compare jitter vs lag"),
            ("Now using", f"{_TRACKER_NAMES.get(tracker, tracker)}, filter {filt}, gestures {gestures}"),
        ]
        for k, v in facts:
            _text(img, k, (pad, y), 0.42, ACCENT, 1, FONT_BOLD)
            y = _paragraph(img, v, pad + 110, y, inner_w - 110, 0.42, WHITE) + 6
        y += 4
        _text(img, "TIPS FOR BEST RESULTS", (pad, y), 0.47, WHITE, 1, FONT_BOLD)
        y += 20
        for tip in (
            "Light your hand from the front; avoid a bright window behind you.",
            "Use a plain background and keep only one hand in view.",
            "Move steadily - the smoothing filter removes small shakes.",
            "Press D to see what the computer sees (masks, landmarks, timings).",
        ):
            y = _paragraph(img, "- " + tip, pad, y, inner_w, 0.42, MUTED)

    footer = "H: next page     Esc: close help     Q: quit"
    tw = cv2.getTextSize(footer, FONT, 0.4, 1)[0][0]
    _text(img, footer, ((x0 + x1 - tw) // 2, y1 - 12), 0.4, MUTED)
