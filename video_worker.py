"""
video_worker.py

Background thread that owns the camera + YOLO26 model and does all the
heavy lifting (capture, tracking, trail drawing). Keeping this off the
Qt/UI thread is what lets the interface stay responsive (fullscreen
toggle, sidebar animation, checkboxes, etc.) while inference is running.

The tracking logic (trails keyed by persistent track id, pruning by wall
clock age, deterministic per-id colors) is ported directly from the
user's tracker26.py, just reorganized so it can be driven live by the UI
instead of hardcoded globals.
"""

import time
import threading
from collections import deque, defaultdict
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal, QMutex, QMutexLocker
from PySide6.QtGui import QImage

from ultralytics import YOLO


# --------------------------------------------------------------------------
# Modes: mirrors the "Full / Top / Bottom / Side" cropping modes from
# tablet26.py. Applied to the raw camera frame before inference.
# --------------------------------------------------------------------------
MODE_FULL = "Full"
MODE_TOP = "Top"
MODE_BOTTOM = "Bottom"
MODE_SIDE = "Side"
MODES = [MODE_FULL, MODE_TOP, MODE_BOTTOM, MODE_SIDE]

# Track "age" presets: how long (seconds) a trail stays on screen after
# its last update. Mirrors tablet26.py's Min/Mid/Max concept, but in wall
# clock time (tracker26.py's TRACK_TIME) rather than missed-frame count,
# since that's the pruning strategy the user's tracking script already uses.
TRACK_AGE_PRESETS = {"Min": 2.0, "Mid": 5.0, "Max": 10.0}
DEFAULT_TRACK_AGE = "Mid"


def to_numpy_array(x):
    """Convert torch tensor / list / scalar to a numpy array, at least 1-D."""
    if x is None:
        return None
    try:
        import torch

        if isinstance(x, torch.Tensor):
            arr = x.cpu().numpy()
        else:
            arr = np.array(x)
    except Exception:
        arr = np.array(x)
    return np.atleast_1d(arr)


def color_from_key(key) -> tuple:
    """Deterministic BGR color from a track key (numeric id or string)."""
    h = abs(hash(key))
    return (int((h * 37) % 256), int((h * 17) % 256), int((h * 79) % 256))


@dataclass
class WorkerSettings:
    """Live-tunable settings, mutated from the UI thread and read from the
    worker thread. Guarded by a QMutex since checkbox state / combo box
    selection can change mid-frame."""

    mode: str = MODE_FULL
    mirror_bottom: bool = False
    track_age_seconds: float = TRACK_AGE_PRESETS[DEFAULT_TRACK_AGE]
    # None => track every class the model knows. Otherwise a set of
    # class ids to keep (passed straight to model.track(classes=...)).
    active_class_ids: Optional[set] = None
    show_boxes: bool = True
    show_trails: bool = True
    clear_requested: bool = False


class VideoWorker(QThread):
    """Owns cv2.VideoCapture + the YOLO26 model, runs the detect/track/draw
    loop, and emits finished frames + metadata back to the UI thread."""

    frame_ready = Signal(QImage)
    model_ready = Signal(dict)  # {class_id: class_name}
    error = Signal(str)
    stopped = Signal()

    def __init__(
        self,
        model_path: str = "yolo26n.pt",
        camera_source=0,
        device: str = "cpu",
        parent=None,
    ):
        super().__init__(parent)
        self.model_path = model_path
        self.camera_source = camera_source
        self.device = device

        self._mutex = QMutex()
        self.settings = WorkerSettings()

        self._running = False
        self.trails: dict = defaultdict(deque)

    # -- Thread-safe setters, called from the UI thread -------------------
    def update_settings(self, **kwargs):
        with QMutexLocker(self._mutex):
            for k, v in kwargs.items():
                setattr(self.settings, k, v)

    def request_clear_trails(self):
        with QMutexLocker(self._mutex):
            self.settings.clear_requested = True

    def _read_settings(self) -> WorkerSettings:
        with QMutexLocker(self._mutex):
            # shallow copy is enough; fields are ints/floats/bools/sets
            return WorkerSettings(**vars(self.settings))

    def stop(self):
        self._running = False

    # -- Frame shaping (mode + mirror), ported from tablet26.py / tracker26.py
    @staticmethod
    def _apply_mode(frame, mode: str, mirror_bottom: bool):
        h, w = frame.shape[:2]
        if h < 2:
            return frame

        if mirror_bottom:
            h_half = h // 2
            top = frame[0:h_half, :, :]
            bottom = frame[h_half:h, :, :]
            frame = np.vstack([top, cv2.flip(bottom, 1)])
            h, w = frame.shape[:2]

        h_half = h // 2
        if mode == MODE_FULL:
            return frame
        if mode == MODE_TOP:
            return frame[0:h_half, :]
        if mode == MODE_BOTTOM:
            return frame[h_half:h, :]
        if mode == MODE_SIDE:
            top = frame[0:h_half, :]
            bottom = frame[h_half:h, :]
            return np.concatenate((top, bottom), axis=1)
        return frame

    def run(self):
        try:
            model = YOLO(self.model_path)
        except Exception as exc:  # noqa: BLE001
            self.error.emit(f"Failed to load model '{self.model_path}': {exc}")
            return

        # model.names -> {id: name}; let the UI populate class checkboxes.
        try:
            self.model_ready.emit(dict(model.names))
        except Exception:
            self.model_ready.emit({})

        cap = cv2.VideoCapture(self.camera_source)
        if not cap.isOpened():
            self.error.emit(f"Cannot open camera/source '{self.camera_source}'")
            return

        self._running = True
        while self._running:
            ok, frame = cap.read()
            if not ok or frame is None:
                self.error.emit("Frame grab failed; stopping.")
                break

            settings = self._read_settings()

            if settings.clear_requested:
                self.trails.clear()
                with QMutexLocker(self._mutex):
                    self.settings.clear_requested = False

            canvas = self._apply_mode(frame, settings.mode, settings.mirror_bottom)

            class_filter = (
                sorted(settings.active_class_ids)
                if settings.active_class_ids is not None
                else None
            )

            results = model.track(
                canvas,
                persist=True,
                device=self.device,
                classes=class_filter,
                verbose=False,
            )

            annotated = (
                results[0].plot() if settings.show_boxes else canvas.copy()
            )

            boxes = results[0].boxes
            xyxys = to_numpy_array(getattr(boxes, "xyxy", None))
            xyxys = np.zeros((0, 4)) if xyxys is None else xyxys.reshape(-1, 4)
            id_arr = to_numpy_array(getattr(boxes, "id", None))
            cls_arr = to_numpy_array(getattr(boxes, "cls", None))

            t = time.time()
            for i, xy in enumerate(xyxys):
                x1, y1, x2, y2 = xy
                cx, cy = float((x1 + x2) / 2.0), float((y1 + y2) / 2.0)
                if id_arr is not None and i < id_arr.shape[0]:
                    key = f"id{int(id_arr[i])}"
                elif cls_arr is not None and i < cls_arr.shape[0]:
                    key = f"cls{int(cls_arr[i])}_f{i}"
                else:
                    key = f"det{i}"
                self.trails[key].append((cx, cy, t))

            max_age = settings.track_age_seconds
            for key in list(self.trails.keys()):
                dq = self.trails[key]
                while dq and (t - dq[0][2]) > max_age:
                    dq.popleft()
                if not dq:
                    del self.trails[key]

            if settings.show_trails:
                self._draw_trails(annotated)

            self._emit_frame(annotated)

        cap.release()
        self.stopped.emit()

    def _draw_trails(self, frame):
        for key, dq in self.trails.items():
            if len(dq) < 2:
                continue
            pts = np.array([[int(p[0]), int(p[1])] for p in dq], dtype=np.int32)
            color = color_from_key(key)
            cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2)
            for i, (x, y, _ts) in enumerate(dq):
                radius = 2 if i < len(dq) - 1 else 4
                cv2.circle(frame, (int(x), int(y)), radius, color, -1)
            nx, ny, _ = dq[-1]
            cv2.putText(
                frame,
                key,
                (int(nx) + 6, int(ny) - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )

    def _emit_frame(self, bgr_frame):
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        # .copy() detaches from the numpy buffer before it's reused/GC'd
        self.frame_ready.emit(qimg.copy())
