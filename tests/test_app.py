"""Stroke model, undo/redo, controller interaction logic and the end-to-end --demo loop."""

import numpy as np
import pytest

from air_canvas.app import M_CLEAR, M_DRAW, M_SELECT, Controller
from air_canvas.canvas import Canvas
from air_canvas.config import DRAW, ERASE, FIST, HOVER, PALM, Config
from air_canvas.ui import DwellClicker, Toolbar


def test_strokes_are_data_and_undo_redo():
    c = Canvas((100, 80))
    c.begin_stroke((0, 0, 255), 4)
    for x in range(10, 60, 5):
        c.add_point((x, 40))
    c.add_point((55.5, 40.2))  # sub-pixel repeat ignored
    c.end_stroke()
    assert len(c.strokes) == 1 and len(c.strokes[0].points) == 10
    c.begin_stroke((0, 255, 0), 2)
    c.add_point((5, 5))
    c.end_stroke()
    assert len(c.strokes) == 2
    assert c.undo() and len(c.strokes) == 1
    assert c.redo() and len(c.strokes) == 2
    c.clear()
    assert c.strokes == []
    assert c.undo() and len(c.strokes) == 2  # clear is undoable
    c.undo()
    c.begin_stroke((1, 1, 1), 3)
    c.add_point((1, 1))
    c.end_stroke()
    assert not c.redo()  # new edit clears the redo stack


def test_empty_stroke_not_committed_and_render_eraser():
    c = Canvas((100, 80))
    c.begin_stroke((0, 0, 255), 6)
    c.end_stroke()
    assert c.strokes == [] and c.undo_stack == []
    c.begin_stroke((0, 0, 255), 6)
    c.add_point((10, 40))
    c.add_point((90, 40))
    c.end_stroke()
    _, alpha = c.render_layer()
    assert alpha[40, 50] == 255 and alpha[10, 50] == 0
    c.begin_stroke((0, 0, 0), 30, "erase")
    c.add_point((50, 40))
    c.end_stroke()
    _, alpha = c.render_layer()
    assert alpha[40, 50] == 0 and alpha[40, 12] == 255  # erased locally only
    board = c.render_board()
    assert tuple(board[40, 12]) == (0, 0, 255) and tuple(board[40, 50]) == (255, 255, 255)


def test_save_png(tmp_path):
    c = Canvas((50, 40))
    p = c.save_png(tmp_path)
    assert p.exists() and p.suffix == ".png"


def test_dwell_clicker_fires_once_with_progress():
    d = DwellClicker(0.4, 0.5)
    assert d.update("undo", 0.0) == (None, 0.0)
    fired, prog = d.update("undo", 0.2)
    assert fired is None and abs(prog - 0.5) < 1e-6
    assert d.update("undo", 0.41)[0] == "undo"
    assert d.update("undo", 1.5)[0] is None  # must leave the button first
    d.update(None, 1.6)
    assert d.update("redo", 1.7)[0] is None
    assert d.update("redo", 2.11)[0] == "redo"


def make_ctrl():
    cfg = Config()
    canvas = Canvas((640, 480))
    tb = Toolbar(cfg.ui, 640)
    return cfg, canvas, tb, Controller(cfg, canvas, tb)


def test_controller_draw_new_stroke_per_mode_change():
    cfg, canvas, tb, ctrl = make_ctrl()
    t = 0.0
    for x in range(100, 200, 10):
        assert ctrl.step((x, 300), DRAW, t) == M_DRAW
        t += 1 / 30
    ctrl.step((200, 300), FIST, t)
    assert len(canvas.strokes) == 1 and canvas.strokes[0].kind == "pen"
    for x in range(100, 140, 10):
        t += 1 / 30
        ctrl.step((x, 300), ERASE, t)
    ctrl.step(None, "none", t + 0.1)
    assert len(canvas.strokes) == 2 and canvas.strokes[1].kind == "erase"


def test_controller_toolbar_dwell_and_no_drawing_on_toolbar():
    cfg, canvas, tb, ctrl = make_ctrl()
    red = tb.center("color:red")
    t = 0.0
    while t < 0.6:
        mode = ctrl.step(red, DRAW, t)  # pointing at the toolbar never draws
        t += 1 / 30
    assert mode == M_SELECT and canvas.strokes == [] and not canvas.drawing
    assert ctrl.color_name == "red"
    t += 1.0
    while t < 2.3:
        ctrl.step(tb.center("size:2"), HOVER, t)
        t += 1 / 30
    assert ctrl.brush == cfg.ui.brush_sizes[2]


def test_controller_palm_hold_clears_after_countdown():
    cfg, canvas, tb, ctrl = make_ctrl()
    for i in range(5):
        ctrl.step((100 + 10 * i, 300), DRAW, i / 30)
    ctrl.step((150, 300), FIST, 0.2)
    assert len(canvas.strokes) == 1
    t = 0.3
    while t < 0.3 + cfg.gesture.clear_hold_s - 0.1:
        assert ctrl.step((150, 300), PALM, t) == M_CLEAR
        t += 1 / 30
    assert len(canvas.strokes) == 1 and 0.8 < ctrl.clear_progress < 1.0
    ctrl.step((150, 300), PALM, t + 0.2)
    assert canvas.strokes == []


def test_pinch_pen_mode_swaps_roles():
    cfg, canvas, tb, ctrl = make_ctrl()
    ctrl.pen_mode = "pinch"
    assert ctrl.gesture_to_mode("pinch") == M_DRAW
    assert ctrl.gesture_to_mode(DRAW) != M_DRAW


@pytest.mark.parametrize(
    "extra",
    [
        ["--tracker", "synthetic", "--filter", "kalman"],
        ["--tracker", "skin", "--detect-every", "3", "--filter", "oneeuro", "--debug"],
        ["--tracker", "color", "--surface", "--view", "board", "--preprocess", "clahe"],
    ],
)
def test_demo_mode_runs_end_to_end(extra):
    from air_canvas.app import AirCanvasApp
    from air_canvas.main import build_config, parse_args

    args = parse_args(["--demo", "--headless", "--max-frames", "120", *extra])
    stats = AirCanvasApp(args, build_config(args)).run()
    assert stats["frames"] == 120
    assert stats["detected"] > 60


def test_demo_script_exercises_toolbar_and_clear():
    """The scripted demo selects colours, undoes and clears via gestures only."""
    from air_canvas.app import AirCanvasApp
    from air_canvas.main import build_config, parse_args

    args = parse_args(["--demo", "--headless", "--max-frames", "600"])
    stats = AirCanvasApp(args, build_config(args)).run()
    assert stats["actions"][:4] == ["color:red", "size:2", "color:blue", "undo"]
    assert "clear" in stats["actions"]


@pytest.mark.parametrize("tracker", ["mediapipe", "color", "skin", "synthetic"])
def test_help_overlay_renders_every_page(tracker):
    from air_canvas.help import PAGES, draw_help

    for page in range(len(PAGES)):
        img = np.full((480, 640, 3), 128, np.uint8)
        draw_help(img, page, tracker, "oneeuro", "rules", "index")
        assert img.std() > 10  # something was drawn over the flat frame


def test_help_key_cycles_pages_and_pauses_drawing():
    from air_canvas.app import AirCanvasApp
    from air_canvas.help import PAGES
    from air_canvas.main import build_config, parse_args

    args = parse_args(["--demo", "--headless", "--max-frames", "200"])
    app = AirCanvasApp(args, build_config(args))
    assert app.help_page is None  # headless runs never show the overlay
    frame = np.zeros((480, 640, 3), np.uint8)
    pages = []
    for _ in range(len(PAGES) + 1):
        assert app.on_key(ord("h"), 0.0, frame)
        pages.append(app.help_page)
    assert pages == [*range(len(PAGES)), None]  # H walks through the pages, then closes
    app.on_key(ord("h"), 0.0, frame)
    assert app.on_key(27, 0.0, frame) and app.help_page is None  # Esc closes help instead of quitting
    assert not app.on_key(27, 0.0, frame)  # ...and quits when help is closed

    app.help_page = 0  # with help open the scripted hand must not draw anything
    stats = app.run()
    assert stats["strokes"] == 0 and stats["actions"] == []


def test_webcam_source_tolerates_dropped_frames(monkeypatch):
    """A few failed reads (USB hiccups) must not end the session; a dead camera must."""
    import numpy as np

    from air_canvas import sources

    class FakeCap:
        def __init__(self, *a):
            self.reads = [False, False, True, False, True] + [False] * 40

        def isOpened(self):
            return True

        def set(self, *a):
            return True

        def get(self, prop):
            return {sources.cv2.CAP_PROP_FRAME_WIDTH: 640, sources.cv2.CAP_PROP_FRAME_HEIGHT: 480}.get(prop, 30)

        def read(self):
            ok = self.reads.pop(0) if self.reads else False
            return ok, (np.zeros((480, 640, 3), np.uint8) if ok else None)

        def release(self):
            pass

    monkeypatch.setattr(sources.cv2, "VideoCapture", FakeCap)
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    frames = list(sources.WebcamSource(0, 640, 480, 30))
    assert [f.index for f in frames] == [0, 1]
