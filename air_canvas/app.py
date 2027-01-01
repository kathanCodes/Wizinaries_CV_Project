"""Application layer: gesture -> whiteboard actions (Controller) and the main loop (AirCanvasApp)."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .canvas import Canvas
from .config import DRAW, ERASE, HOVER, NONE, OUTPUT_DIR, PALM, PINCH, Config
from .help import PAGES as HELP_PAGES
from .help import draw_help
from .pipeline import FrameResult, VisionPipeline
from .sources import Frame, Source, SyntheticSource, VideoSource, WebcamSource
from .surface import SurfaceMapper
from .synthetic import SyntheticVideo, demo_segments
from .trackers import TRACKERS
from .tracking import FILTERS
from .ui import (
    DwellClicker,
    Toolbar,
    debug_thumbnails,
    draw_banner,
    draw_cursor,
    draw_hud,
    draw_progress_ring,
    paste_preview,
)

# Interaction modes
M_DRAW, M_HOVER, M_ERASE, M_CLEAR, M_IDLE, M_SELECT = "draw", "hover", "erase", "clear", "idle", "select"


@dataclass
class Message:
    text: str
    until: float


class Controller:
    """Turns (fingertip, debounced gesture) into canvas edits and toolbar clicks.

    No OpenCV windows here, so it is unit-testable and reused by --headless runs.
    """

    def __init__(self, cfg: Config, canvas: Canvas, toolbar: Toolbar, mapper: SurfaceMapper | None = None) -> None:
        self.cfg, self.canvas, self.toolbar, self.mapper = cfg, canvas, toolbar, mapper
        self.color_name, self.color = cfg.ui.colors[0]
        self.size_idx = 1
        self.eraser_tool = False
        self.view = "camera"  # or "board"
        self.mode = M_IDLE
        self.pen_mode = cfg.gesture.pen_mode
        self.dwell = DwellClicker(cfg.ui.dwell_s, cfg.ui.dwell_cooldown_s)
        self.dwell_progress, self.hovered = 0.0, None
        self.palm_start: float | None = None
        self.clear_progress = 0.0
        self._cleared = False
        self.messages: list[Message] = []
        self.actions_fired: list[str] = []
        self._stroke_mode: str | None = None

    @property
    def brush(self) -> int:
        return self.cfg.ui.brush_sizes[self.size_idx]

    def gesture_to_mode(self, g: str) -> str:
        draw_g, hover_g = (DRAW, PINCH) if self.pen_mode == "index" else (PINCH, DRAW)
        if g == draw_g:
            return M_DRAW
        if g in (hover_g, HOVER):
            return M_HOVER
        if g == ERASE:
            return M_ERASE
        if g == PALM:
            return M_CLEAR
        return M_IDLE  # FIST, NONE, unknown

    def to_canvas(self, tip):
        """Fingertip (camera px) -> canvas coordinates (board coords in surface mode)."""
        if tip is None:
            return None
        if self.mapper is not None:
            if not self.mapper.ready:
                return None
            q = self.mapper.map_point(tip)
            return q if self.mapper.inside(q) else None
        return tip

    def flash(self, text: str, t: float, dur: float = 1.5) -> None:
        self.messages = [m for m in self.messages if m.until > t] + [Message(text, t + dur)]

    def step(self, tip, gesture: str, t: float) -> str:
        mode = self.gesture_to_mode(gesture)
        if mode in (M_DRAW, M_HOVER) and self.toolbar.in_toolbar(tip):
            mode = M_SELECT  # never draw on the toolbar: pointing there selects

        # --- strokes: a new stroke starts on every mode change
        cpt = self.to_canvas(tip)
        if mode in (M_DRAW, M_ERASE) and cpt is not None:
            erase = mode == M_ERASE or self.eraser_tool
            if not self.canvas.drawing or self._stroke_mode != mode:
                if erase:
                    self.canvas.begin_stroke((0, 0, 0), 2 * self.cfg.ui.eraser_radius, "erase")
                else:
                    self.canvas.begin_stroke(self.color, self.brush, "pen")
                self._stroke_mode = mode
            self.canvas.add_point(cpt)
        else:
            self.canvas.end_stroke()
            self._stroke_mode = None

        # --- dwell clicking on toolbar buttons
        btn = self.toolbar.hit(tip) if mode in (M_HOVER, M_SELECT) else None
        self.hovered = btn.action if btn else None
        fired, self.dwell_progress = self.dwell.update(self.hovered, t)
        if fired:
            self.apply(fired, t)

        # --- open palm held -> clear with countdown
        if mode == M_CLEAR:
            if self.palm_start is None:
                self.palm_start = t
            self.clear_progress = (t - self.palm_start) / self.cfg.gesture.clear_hold_s
            if self.clear_progress >= 1.0 and not self._cleared:
                self.canvas.clear()
                self._cleared = True
                self.actions_fired.append("clear")
                self.flash("Cleared", t)
        else:
            self.palm_start, self.clear_progress, self._cleared = None, 0.0, False
        self.mode = mode
        return mode

    def apply(self, action: str, t: float, background: np.ndarray | None = None) -> None:
        """Execute a toolbar / keyboard action."""
        self.actions_fired.append(action)
        if action.startswith("color:"):
            name = action.split(":", 1)[1]
            self.color_name, self.color = next((n, c) for n, c in self.cfg.ui.colors if n == name)
            self.eraser_tool = False
            self.flash(f"Colour: {name}", t)
        elif action.startswith("size:"):
            self.size_idx = int(action.split(":", 1)[1])
            self.flash(f"Brush: {self.brush}px", t)
        elif action == "eraser":
            self.eraser_tool = not self.eraser_tool
            self.flash("Eraser tool " + ("on" if self.eraser_tool else "off"), t)
        elif action == "undo":
            self.flash("Undo" if self.canvas.undo() else "Nothing to undo", t)
        elif action == "redo":
            self.flash("Redo" if self.canvas.redo() else "Nothing to redo", t)
        elif action == "clear":
            self.canvas.clear()
            self.flash("Cleared", t)
        elif action == "save":
            self.flash(f"Saved {self.canvas.save_png(OUTPUT_DIR).name}", t, 2.5)
        elif action == "view":
            self.view = "board" if self.view == "camera" else "camera"
            self.flash(f"View: {self.view}", t)


def build_source(args, cfg: Config, toolbar_for_demo: Toolbar | None) -> Source:
    if args.source == "demo":
        w, h = cfg.capture.width, cfg.capture.height
        segs = demo_segments(toolbar_for_demo.center, w, h)
        return SyntheticSource(
            SyntheticVideo(segs, condition=args.demo_condition, size=(w, h), fps=30.0, marker=True),
            loop=not args.max_frames,
        )
    if args.source == "video":
        if not args.video:
            raise SystemExit("--source video needs --video PATH")
        return VideoSource(args.video, loop=args.loop)
    return WebcamSource(args.camera, cfg.capture.width, cfg.capture.height, cfg.capture.fps)


class AirCanvasApp:
    WIN = "Air Canvas"
    BOARD_WIN = "Rectified board"

    def __init__(self, args: argparse.Namespace, cfg: Config) -> None:
        self.args, self.cfg = args, cfg
        w, h = cfg.capture.width, cfg.capture.height
        if cfg.preprocess.resize_width:
            h, w = int(round(h * cfg.preprocess.resize_width / w)), cfg.preprocess.resize_width
        self.toolbar = Toolbar(cfg.ui, w)
        self.source = build_source(args, cfg, self.toolbar)
        self.pipeline = VisionPipeline(
            cfg, args.tracker, args.gestures, args.filter, args.detect_every, clahe=args.preprocess == "clahe"
        )
        self.mapper = SurfaceMapper(cfg.surface) if args.surface else None
        canvas_size = self.mapper.size if self.mapper else (w, h)
        self.canvas = Canvas(canvas_size)
        self.ctrl = Controller(cfg, self.canvas, self.toolbar, self.mapper)
        self.ctrl.view = args.view
        self.debug = args.debug
        # in-app help overlay: page index, or None when closed; shown at start-up in interactive runs
        self.help_page: int | None = None if (args.headless or getattr(args, "no_help", False)) else 0
        self.tracker_cycle = list(TRACKERS) + (["synthetic"] if args.source == "demo" else [])
        self.writer: cv2.VideoWriter | None = None
        self.out_writer: cv2.VideoWriter | None = None  # rendered view (--record-output)
        self.fps = 0.0
        self.stats = {"frames": 0, "detected": 0, "flow": 0}
        self._last_t = None
        self._timing_avg: dict[str, float] = {}
        if self.mapper and args.source == "demo":
            # demo has no real surface: use a fixed trapezoid as if a sheet were on the desk
            self.mapper.set_corners(np.array([[150, 120], [510, 110], [600, 450], [60, 460]], np.float32))

    # ---------------------------------------------------------------- rendering
    def render(self, res: FrameResult, t: float) -> np.ndarray:
        frame = res.frame
        h, w = frame.shape[:2]
        cam = frame.copy()
        if self.debug:
            self.pipeline.tracker.draw_debug(cam, res.obs)
        ctrl = self.ctrl
        cursor = res.tip
        if self.mapper is not None and self.mapper.ready:
            self.mapper.draw(cam)
            col, al = self.canvas.render_layer()
            layer = (self.mapper.to_camera(col, (w, h)), self.mapper.to_camera(al, (w, h)))
        else:
            if self.mapper is not None:
                self.mapper.draw(cam)
            layer = self.canvas.render_layer()
        if ctrl.view == "camera":
            out = self.canvas.composite(cam, layer)
        else:
            board = self.canvas.render_board()
            if self.mapper is not None:  # board coords -> window size
                sx, sy = w / board.shape[1], h / board.shape[0]
                board = cv2.resize(board, (w, h))
                q = ctrl.to_canvas(res.tip)
                cursor = (q[0] * sx, q[1] * sy) if q else (res.tip if self.toolbar.in_toolbar(res.tip) else None)
            out = board
            paste_preview(out, cam, self.cfg.ui.preview_scale)
        self.toolbar.draw(out, ctrl.color_name, ctrl.size_idx, ctrl.eraser_tool, ctrl.hovered)
        draw_cursor(out, cursor, ctrl.mode, ctrl.color, ctrl.brush, self.cfg.ui.eraser_radius)
        if ctrl.hovered and ctrl.dwell_progress > 0 and res.tip is not None:
            draw_progress_ring(out, res.tip, ctrl.dwell_progress)
        if ctrl.mode == M_CLEAR and res.tip is not None:
            draw_progress_ring(out, res.tip, ctrl.clear_progress, 34, (0, 0, 255), 6)
            remaining = max(0.0, self.cfg.gesture.clear_hold_s * (1 - ctrl.clear_progress))
            if remaining > 0:
                draw_banner(out, f"Clear in {remaining:.1f}s", (0, 0, 255))
        if self.debug:
            if res.raw_tip is not None:
                cv2.circle(out, tuple(int(v) for v in res.raw_tip), 4, (0, 0, 255), -1)  # raw measurement
            if res.prediction is not None:
                cv2.drawMarker(
                    out, tuple(int(v) for v in res.prediction), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 14, 2
                )
            masks = self.pipeline.tracker.debug_masks(res.obs)
            if self.mapper is not None and self.mapper.ready:
                masks["rectified"] = self.mapper.rectify(frame)
            debug_thumbnails(out, masks, self.cfg.ui.debug_thumb_w, self.cfg.ui.toolbar_h + 4)
        if self.help_page is not None:  # help overlay replaces the HUD while open
            draw_help(
                out,
                self.help_page,
                self.pipeline.tracker.name,
                self.pipeline.filter_name,
                self.args.gestures,
                ctrl.pen_mode,
            )
            return out
        lines = [
            f"FPS {self.fps:5.1f} | tracker {self.pipeline.tracker.name} | filter {self.pipeline.filter_name}"
            f" | gestures {self.args.gestures}",
            f"hand {'YES' if res.obs.detected else 'no '} | gesture {res.gesture} | mode {ctrl.mode}"
            f" | {'ERASER' if ctrl.eraser_tool else ctrl.color_name} {ctrl.brush}px | view {ctrl.view}"
            + (" | flow" if res.used_flow else "")
            + " | H: help",
        ]
        if self.debug:
            lines.append(" ".join(f"{k} {v:.1f}" for k, v in self._timing_avg.items()) + " ms")
        draw_hud(out, lines)
        msgs = [m for m in ctrl.messages if m.until > t]
        if msgs:
            cv2.putText(
                out,
                msgs[-1].text,
                (10, self.cfg.ui.toolbar_h + 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                4,
                cv2.LINE_AA,
            )
            cv2.putText(
                out,
                msgs[-1].text,
                (10, self.cfg.ui.toolbar_h + 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return out

    # ---------------------------------------------------------------- input
    def on_mouse(self, event, x, y, flags, param) -> None:
        if self.mapper is not None and event == cv2.EVENT_LBUTTONDOWN and not self.toolbar.in_toolbar((x, y)):
            self.mapper.add_corner((x, y))

    def on_key(self, k: int, t: float, frame: np.ndarray) -> bool:
        """Returns False to quit."""
        c = self.ctrl
        if k in (ord("h"), ord("?")):  # open help / next page / close after the last page
            nxt = 0 if self.help_page is None else self.help_page + 1
            self.help_page = nxt if nxt < len(HELP_PAGES) else None
            return True
        if k == 27 and self.help_page is not None:  # Esc closes the help before it quits
            self.help_page = None
            return True
        if k in (ord("q"), 27):
            return False
        keymap = {
            ord("c"): "clear",
            ord("s"): "save",
            ord("z"): "undo",
            ord("y"): "redo",
            ord("v"): "view",
            ord("e"): "eraser",
        }
        if k in keymap:
            c.apply(keymap[k], t)
        elif ord("1") <= k <= ord("6"):
            idx = k - ord("1")
            if idx < len(self.cfg.ui.colors):
                c.apply(f"color:{self.cfg.ui.colors[idx][0]}", t)
        elif k in (ord("+"), ord("=")):
            c.apply(f"size:{min(c.size_idx + 1, len(self.cfg.ui.brush_sizes) - 1)}", t)
        elif k in (ord("-"), ord("_")):
            c.apply(f"size:{max(c.size_idx - 1, 0)}", t)
        elif k == ord("d"):
            self.debug = not self.debug
        elif k == ord("t"):
            cur = self.pipeline.tracker.name
            nxt = (
                self.tracker_cycle[(self.tracker_cycle.index(cur) + 1) % len(self.tracker_cycle)]
                if cur in self.tracker_cycle
                else self.tracker_cycle[0]
            )
            try:
                self.pipeline.set_tracker(nxt)
                c.flash(f"Tracker: {nxt}", t)
            except Exception as exc:  # e.g. model missing
                c.flash(f"Tracker {nxt} failed: {exc}"[:70], t, 3)
        elif k == ord("f"):
            nxt = FILTERS[(FILTERS.index(self.pipeline.filter_name) + 1) % len(FILTERS)]
            self.pipeline.set_filter(nxt)
            c.flash(f"Filter: {nxt}", t)
        elif k == ord("p"):
            c.pen_mode = "pinch" if c.pen_mode == "index" else "index"
            c.flash(f"Pen-down gesture: {c.pen_mode}", t)
        elif k == ord("b") and hasattr(self.pipeline.tracker, "use_bgsub"):
            self.pipeline.tracker.use_bgsub = not self.pipeline.tracker.use_bgsub
            c.flash(f"Background subtraction {'on' if self.pipeline.tracker.use_bgsub else 'off'}", t)
        elif self.mapper is not None and k == ord("r"):
            self.mapper.reset()
            c.flash("Surface reset: click 4 corners or press A", t)
        elif self.mapper is not None and k == ord("a"):
            how = self.mapper.auto_detect(frame)
            c.flash(f"Surface: {how}" if how else "No ArUco sheet / paper found", t)
        return True

    # ---------------------------------------------------------------- loop
    def run(self) -> dict:
        headless = self.args.headless
        if not headless:
            cv2.namedWindow(self.WIN, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(self.WIN, self.on_mouse)
        wall0 = time.perf_counter()
        try:
            for fr in self.source:
                if not self._step(fr, headless):
                    break
                if self.args.max_frames and self.stats["frames"] >= self.args.max_frames:
                    break
        finally:
            self.canvas.end_stroke()
            self.source.close()
            self.pipeline.close()
            if self.writer is not None:
                self.writer.release()
            if self.out_writer is not None:
                self.out_writer.release()
            if not headless:
                cv2.destroyAllWindows()
        self.stats["wall_s"] = time.perf_counter() - wall0
        self.stats["avg_fps"] = self.stats["frames"] / max(self.stats["wall_s"], 1e-9)
        self.stats["strokes"] = len(self.canvas.strokes)
        self.stats["actions"] = list(self.ctrl.actions_fired)
        self.stats["timing_ms"] = {k: round(v, 2) for k, v in self._timing_avg.items()}
        return self.stats

    def _step(self, fr: Frame, headless: bool) -> bool:
        if self.args.record and self.writer is None:
            h, w = fr.image.shape[:2]
            self.writer = cv2.VideoWriter(self.args.record, cv2.VideoWriter_fourcc(*"mp4v"), self.source.fps, (w, h))
        if self.writer is not None:
            self.writer.write(fr.image)  # raw frames => the session can be re-processed exactly
        res = self.pipeline.process(fr.image, fr.t, fr.meta)
        # while the help overlay is open the hand is tracked but nothing is drawn
        self.ctrl.step(
            None if self.help_page is not None else res.tip, NONE if self.help_page is not None else res.gesture, fr.t
        )
        a = time.perf_counter()
        out = self.render(res, fr.t)
        if self.mapper is not None and self.mapper.ready and not headless:
            col, al = self.canvas.render_layer()
            cv2.imshow(self.BOARD_WIN, self.canvas.composite(self.mapper.rectify(res.frame), (col, al)))
        timings = dict(capture=fr.capture_ms, **res.timings, render=(time.perf_counter() - a) * 1000)
        for k, v in timings.items():
            self._timing_avg[k] = 0.9 * self._timing_avg.get(k, v) + 0.1 * v
        now = time.perf_counter()
        if self._last_t is not None:
            inst = 1.0 / max(now - self._last_t, 1e-6)
            self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
        self._last_t = now
        self.stats["frames"] += 1
        self.stats["detected"] += int(res.obs.detected)
        self.stats["flow"] += int(res.used_flow)
        if getattr(self.args, "record_output", None):
            if self.out_writer is None:
                self.out_writer = cv2.VideoWriter(
                    self.args.record_output,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    self.source.fps,
                    (out.shape[1], out.shape[0]),
                )
            self.out_writer.write(out)
        if self.args.save_last and self.args.max_frames and self.stats["frames"] >= self.args.max_frames:
            cv2.imwrite(self.args.save_last, out)
        if headless:
            return True
        cv2.imshow(self.WIN, out)
        delay = 1 if self.source.is_live else max(1, int(1000 / self.source.fps) - 5) if self.args.realtime else 1
        k = cv2.waitKey(delay) & 0xFF
        if k != 255 and not self.on_key(k, fr.t, res.frame):
            return False
        try:
            if cv2.getWindowProperty(self.WIN, cv2.WND_PROP_VISIBLE) < 1:
                return False
        except cv2.error:
            return False
        return True
