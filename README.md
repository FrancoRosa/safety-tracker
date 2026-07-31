# YOLO26 Tracker UI

A PySide6 (Qt) tablet/kiosk UI around your `tracker26.py` tracking logic —
same `model.track(persist=True)` + trail-drawing approach, wrapped in a
proper GUI instead of hand-drawn OpenCV buttons.

## Install

## Create a venv

`python3 -m venv venv`

### CPU-only (no NVIDIA packages)

`ultralytics` depends on `torch`/`torchvision`, and PyPI's default torch
build is CUDA-enabled -- it drags in `nvidia-cublas-cu12`,
`nvidia-cudnn-cu12`, `nvidia-nccl-cu12`, etc. even if you never touch a
GPU. Install the CPU-only torch build _first_ so pip sees that
requirement as already satisfied when it gets to `ultralytics`:

```bash
pip install -r requirements-cpu-torch.txt
pip install -r requirements.txt
```

Verify no `nvidia-*` packages made it in:

```bash
pip list | grep -i nvidia   # should print nothing
```

`VideoWorker` already defaults to `device="cpu"` when constructed in
`main_window.py`, so no code changes are needed either way.

### With GPU (if you ever want it)

```bash
pip install -r requirements.txt
```

and pass `device="cuda"` when constructing `VideoWorker` (see
"Extending" below).

Put `yolo26n.pt` (or your own `.pt`) in this folder, or type its path into
the "Model" field in the sidebar.

## Run

```bash
python main.py
```

## What's in the UI

- **Source panel** — model path + camera index (or a video file path/URL),
  Start/Stop.
- **View mode** — Full / Top / Bottom / Side, same crop modes as the
  reference `tablet26.py`, plus a "Mirror bottom half" checkbox (matches
  the top/bottom mirror behavior in your `tracker26.py`).
- **Trail length (age)** — Min / Mid / Max radio buttons. These map to
  how long (in seconds) a track's trail stays on screen before it's
  pruned — Min=2s, Mid=5s (your script's original `TRACK_TIME`), Max=10s.
  Edit `TRACK_AGE_PRESETS` in `video_worker.py` to change these.
- **Display** — toggle detection boxes and/or trails independently.
- **Track these classes** — checkboxes for every class the loaded model
  knows (populated from `model.names` once the model loads), with
  All/None shortcuts. Unchecked classes are excluded via YOLO's own
  `classes=` filter, so the model does less work, not just hides drawing.
- **Clear tracks** — wipes all trail history without restarting the
  camera/model.
- **Top bar** — `☰ Menu` hides/shows the whole sidebar (also bound to `M`),
  `⛶ Fullscreen` toggles fullscreen (also `F11`, `Esc` to exit).

## Architecture notes

- `video_worker.py` — a `QThread` that owns the camera + model and runs
  the capture → `model.track()` → trail-update → draw loop, exactly as in
  `tracker26.py`, just reading live settings (mode, age, active classes)
  from a mutex-guarded `WorkerSettings` object instead of hardcoded
  globals. Frames are emitted as `QImage` signals — inference never blocks
  the UI thread.
- `main_window.py` — all the widgets (`Sidebar`, `TopBar`, `VideoLabel`,
  `MainWindow`) and the signal/slot wiring between them and the worker.
- Trail keys, pruning-by-wall-clock-age, and per-id deterministic colors
  are lifted directly from `tracker26.py`'s `to_numpy_array`/
  `color_from_key`/`trails` logic.

## Extending

- Multiple cameras: instantiate a second `VideoWorker` + `VideoLabel` pair.
- GPU: pass `device="cuda"` (or `"mps"`) when constructing `VideoWorker`,
  or add a device dropdown next to the model path field.
- Recording: hook a `cv2.VideoWriter` into `VideoWorker._emit_frame`
  before the BGR→RGB conversion.
