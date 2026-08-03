"""
main_window.py

The Qt UI shell. Layout:

  ┌───────────────────────────────────────────────┐
  │ [☰] [⛶]                             360 Tracker│  <- floating top bar
  ├───────────┬─────────────────────────────────────┤
  │  Sidebar  │                                     │
  │  (hideable│           Video feed                │
  │   panel)  │                                     │
  └───────────┴─────────────────────────────────────┘

The sidebar covers everything the reference tablet26.py drew by hand as
cv2 buttons: mode select, class toggles, tracker "age" (Min/Mid/Max),
clear tracks, mirror. Fullscreen and "hide menus" are dedicated buttons
in the floating top bar so they stay reachable even with the sidebar
collapsed.
"""

import sys

from PySide6.QtCore import Qt, QPropertyAnimation, QEasingCurve, Signal
from PySide6.QtGui import QPixmap, QKeySequence, QShortcut, QImage
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QComboBox,
    QCheckBox,
    QScrollArea,
    QGroupBox,
    QRadioButton,
    QButtonGroup,
    QLineEdit,
    QFormLayout,
    QSizePolicy,
    QFrame,
)

from video_worker import VideoWorker, MODES, TRACK_AGE_PRESETS, DEFAULT_TRACK_AGE
from camera_list import list_cameras_linux  # adjust to your actual module name
SIDEBAR_WIDTH = 260


class VideoLabel(QLabel):
    """Black-background video surface that scales the incoming frame to
    fit while preserving aspect ratio."""

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background-color: #0b0b0f;")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._last_pixmap: QPixmap | None = None

    def set_frame(self, image: QImage):
        pix = QPixmap.fromImage(image)
        self._last_pixmap = pix
        self._rescale()

    def resizeEvent(self, event):
        self._rescale()
        super().resizeEvent(event)

    def _rescale(self):
        if self._last_pixmap is None:
            return
        scaled = self._last_pixmap.scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.setPixmap(scaled)


class Sidebar(QWidget):
    """Collapsible control panel. Emits high-level signals; MainWindow
    wires them to the VideoWorker."""

    mode_changed = Signal(str)
    mirror_toggled = Signal(bool)
    age_changed = Signal(float)
    classes_changed = Signal(object)  # set[int] or None (== all)
    clear_clicked = Signal()
    show_boxes_toggled = Signal(bool)
    show_trails_toggled = Signal(bool)
    start_clicked = Signal(str, int)  # model_path, camera_source
    stop_clicked = Signal()

    def __init__(self):
        super().__init__()
        # self.setFixedWidth(SIDEBAR_WIDTH)
        self.setMinimumWidth(0)
        self.setMaximumWidth(SIDEBAR_WIDTH)
        self.setStyleSheet(
            """
            QWidget { background-color: #17171d; color: #e8e8ec; }
            QGroupBox {
                border: 1px solid #2c2c35; border-radius: 8px;
                margin-top: 10px; padding-top: 8px; font-weight: 600;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
            QPushButton {
                background-color: #2a2a33; border: none; border-radius: 6px;
                padding: 8px; color: #e8e8ec;
            }
            QPushButton:hover { background-color: #34343f; }
            QPushButton:pressed { background-color: #40404d; }
            QLineEdit, QComboBox {
                background-color: #0f0f13; border: 1px solid #2c2c35;
                border-radius: 6px; padding: 4px 6px; color: #e8e8ec;
            }
            QCheckBox, QRadioButton { spacing: 8px; }
            QScrollArea { border: none; }
            """
        )

        self._class_checkboxes: dict[int, QCheckBox] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        # --- Source / model -------------------------------------------------
        source_box = QGroupBox("Source")
        form = QFormLayout(source_box)
        self.model_path_edit = QLineEdit("yolo26n.pt")
        # self.camera_edit = QLineEdit("0")
        # form.addRow("Model", self.model_path_edit)
        self.camera_combo = QComboBox()
        self._populate_cameras()

        refresh_row = QHBoxLayout()
        self.refresh_cameras_btn = QPushButton("⟳")
        self.refresh_cameras_btn.setFixedWidth(32)
        self.refresh_cameras_btn.clicked.connect(self._populate_cameras)
        refresh_row.addWidget(self.camera_combo, stretch=1)
        refresh_row.addWidget(self.refresh_cameras_btn)
        form.addRow("Camera", refresh_row)

        start_stop_row = QHBoxLayout()
        self.start_btn = QPushButton("Start")
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        start_stop_row.addWidget(self.start_btn)
        start_stop_row.addWidget(self.stop_btn)
        form.addRow(start_stop_row)
        root.addWidget(source_box)

        self.start_btn.clicked.connect(
            lambda: self.start_clicked.emit(
                self.model_path_edit.text().strip(),
                self.camera_combo.currentData(),
            )
        )
        self.stop_btn.clicked.connect(self.stop_clicked.emit)

        # --- Mode ------------------------------------------------------------
        mode_box = QGroupBox("View mode")
        mode_layout = QVBoxLayout(mode_box)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(MODES)
        self.mode_combo.currentTextChanged.connect(self.mode_changed.emit)
        mode_layout.addWidget(self.mode_combo)

        self.mirror_check = QCheckBox("Mirror bottom half")
        self.mirror_check.toggled.connect(self.mirror_toggled.emit)
        mode_layout.addWidget(self.mirror_check)
        root.addWidget(mode_box)

        # --- Tracker age -------------------------------------------------
        age_box = QGroupBox("Trail length (age)")
        age_layout = QHBoxLayout(age_box)
        self.age_group = QButtonGroup(self)
        for label in TRACK_AGE_PRESETS:
            rb = QRadioButton(label)
            if label == DEFAULT_TRACK_AGE:
                rb.setChecked(True)
            self.age_group.addButton(rb)
            age_layout.addWidget(rb)
            rb.toggled.connect(self._on_age_toggled)
        root.addWidget(age_box)

        # --- Display toggles ----------------------------------------------
        display_box = QGroupBox("Display")
        display_layout = QVBoxLayout(display_box)
        self.show_boxes_check = QCheckBox("Show boxes")
        self.show_boxes_check.setChecked(True)
        self.show_boxes_check.toggled.connect(self.show_boxes_toggled.emit)
        self.show_trails_check = QCheckBox("Show trails")
        self.show_trails_check.setChecked(True)
        self.show_trails_check.toggled.connect(self.show_trails_toggled.emit)
        display_layout.addWidget(self.show_boxes_check)
        display_layout.addWidget(self.show_trails_check)
        root.addWidget(display_box)

        # --- Classes to track ----------------------------------------------
        classes_box = QGroupBox("Track these classes")
        classes_v = QVBoxLayout(classes_box)

        sel_row = QHBoxLayout()
        self.select_all_btn = QPushButton("All")
        self.select_none_btn = QPushButton("None")
        self.select_all_btn.clicked.connect(lambda: self._set_all_classes(True))
        self.select_none_btn.clicked.connect(lambda: self._set_all_classes(False))
        sel_row.addWidget(self.select_all_btn)
        sel_row.addWidget(self.select_none_btn)
        classes_v.addLayout(sel_row)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self._classes_container = QWidget()
        self._classes_layout = QVBoxLayout(self._classes_container)
        self._classes_layout.setSpacing(2)
        self._classes_layout.addStretch(1)
        scroll.setWidget(self._classes_container)
        classes_v.addWidget(scroll)
        root.addWidget(classes_box, stretch=1)

        # --- Clear tracks ----------------------------------------------------
        self.clear_btn = QPushButton("Clear tracks")
        self.clear_btn.clicked.connect(self.clear_clicked.emit)
        root.addWidget(self.clear_btn)

    # -- Class list population, called once the model reports its names ---
    def populate_classes(self, id_to_name: dict[int, str]):
        # remove any previous entries
        for cb in self._class_checkboxes.values():
            cb.setParent(None)
        self._class_checkboxes.clear()

        for class_id in sorted(id_to_name):
            name = id_to_name[class_id]
            cb = QCheckBox(name)
            cb.setChecked(True)
            cb.toggled.connect(self._emit_active_classes)
            self._classes_layout.insertWidget(
                self._classes_layout.count() - 1, cb
            )
            self._class_checkboxes[class_id] = cb
        self._emit_active_classes()

    def _set_all_classes(self, checked: bool):
        for cb in self._class_checkboxes.values():
            cb.setChecked(checked)
        # _emit_active_classes fires per-checkbox via toggled signal

    def _emit_active_classes(self):
        if not self._class_checkboxes:
            self.classes_changed.emit(None)
            return
        active = {cid for cid, cb in self._class_checkboxes.items() if cb.isChecked()}
        # All checked == None (no filter, matches "no classes= restriction")
        if len(active) == len(self._class_checkboxes):
            self.classes_changed.emit(None)
        else:
            self.classes_changed.emit(active)

    def _on_age_toggled(self, checked: bool):
        if not checked:
            return
        rb = self.sender()
        self.age_changed.emit(TRACK_AGE_PRESETS[rb.text()])

    def set_running_state(self, running: bool):
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.model_path_edit.setEnabled(not running)
        self.camera_combo.setEnabled(not running)

    def _populate_cameras(self):
        current_idx = self.camera_combo.currentData()
        self.camera_combo.clear()
        for idx, name in list_cameras_linux():
            self.camera_combo.addItem(f"{name} (/dev/video{idx})", userData=idx)
        if current_idx is not None:
            pos = self.camera_combo.findData(current_idx)
            if pos >= 0:
                self.camera_combo.setCurrentIndex(pos)

class TopBar(QWidget):
    """Floating strip with the hide-menu and fullscreen toggle buttons."""

    toggle_menu_clicked = Signal()
    toggle_fullscreen_clicked = Signal()

    def __init__(self):
        super().__init__()
        self.setStyleSheet(
            """
            QWidget { background-color: rgba(23,23,29,220); }
            QPushButton {
                background-color: #2a2a33; border: none; border-radius: 6px;
                color: #e8e8ec; padding: 8px 14px; font-size: 14px;
            }
            QPushButton:hover { background-color: #34343f; }
            QLabel { color: #e8e8ec; font-weight: 600; font-size: 14px; }
            """
        )
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)

        self.menu_btn = QPushButton("☰ Menu")
        self.fullscreen_btn = QPushButton("⛶ Fullscreen")
        self.menu_btn.clicked.connect(self.toggle_menu_clicked.emit)
        self.fullscreen_btn.clicked.connect(self.toggle_fullscreen_clicked.emit)

        title = QLabel("Safety camera")

        layout.addWidget(self.menu_btn)
        layout.addWidget(self.fullscreen_btn)
        layout.addStretch(1)
        layout.addWidget(title)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Safety Camera")
        self.resize(1400, 900)
        self.setStyleSheet("QMainWindow { background-color: #0b0b0f; }")

        self.worker: VideoWorker | None = None
        self._is_fullscreen = False
        self._sidebar_visible = True

        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.top_bar = TopBar()
        outer.addWidget(self.top_bar)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        outer.addLayout(body, stretch=1)

        self.sidebar = Sidebar()
        body.addWidget(self.sidebar)

        self.video_label = VideoLabel()
        body.addWidget(self.video_label, stretch=1)

        self._sidebar_anim = QPropertyAnimation(self.sidebar, b"maximumWidth")
        self._sidebar_anim.setDuration(180)
        self._sidebar_anim.setEasingCurve(QEasingCurve.InOutCubic)

        # -- wire signals ---------------------------------------------------
        self.top_bar.toggle_menu_clicked.connect(self.toggle_sidebar)
        self.top_bar.toggle_fullscreen_clicked.connect(self.toggle_fullscreen)

        self.sidebar.start_clicked.connect(self.start_worker)
        self.sidebar.stop_clicked.connect(self.stop_worker)
        self.sidebar.clear_clicked.connect(self._on_clear_clicked)
        self.sidebar.mode_changed.connect(lambda m: self._update_worker(mode=m))
        self.sidebar.mirror_toggled.connect(
            lambda v: self._update_worker(mirror_bottom=v)
        )
        self.sidebar.age_changed.connect(
            lambda secs: self._update_worker(track_age_seconds=secs)
        )
        self.sidebar.classes_changed.connect(
            lambda ids: self._update_worker(active_class_ids=ids)
        )
        self.sidebar.show_boxes_toggled.connect(
            lambda v: self._update_worker(show_boxes=v)
        )
        self.sidebar.show_trails_toggled.connect(
            lambda v: self._update_worker(show_trails=v)
        )

        # -- keyboard shortcuts ----------------------------------------------
        QShortcut(QKeySequence(Qt.Key_F11), self, activated=self.toggle_fullscreen)
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self._exit_fullscreen)
        QShortcut(QKeySequence(Qt.Key_M), self, activated=self.toggle_sidebar)

    # -- top bar actions ------------------------------------------------------
    def toggle_fullscreen(self):
        if self._is_fullscreen:
            self.showNormal()
            self.top_bar.fullscreen_btn.setText("⛶ Fullscreen")
        else:
            self._sidebar_visible = False
            self.showFullScreen()
            self.top_bar.fullscreen_btn.setText("⛶ Exit fullscreen")
        self._is_fullscreen = not self._is_fullscreen

    def _exit_fullscreen(self):
        if self._is_fullscreen:
            self.toggle_fullscreen()

    def toggle_sidebar(self):
        print("Toggle menu")
        target = 0 if self._sidebar_visible else SIDEBAR_WIDTH
        self._sidebar_anim.stop()
        self._sidebar_anim.setStartValue(self.sidebar.width())
        self._sidebar_anim.setEndValue(target)
        self._sidebar_anim.start()
        self._sidebar_visible = not self._sidebar_visible

    # -- worker lifecycle -------------------------------------------------
    def start_worker(self, model_path: str, camera_index: int):
        if self.worker is not None:
            return
        # allow numeric camera index or a path/URL
        # cam: object = int(camera_source) if camera_source.isdigit() else camera_source

        self.worker = VideoWorker(model_path=model_path or "yolo26n.pt", camera_source=camera_index)
        self.worker.frame_ready.connect(self.video_label.set_frame)
        self.worker.model_ready.connect(self.sidebar.populate_classes)
        self.worker.error.connect(self._on_worker_error)
        self.worker.stopped.connect(self._on_worker_stopped)

        # push current sidebar state into the worker before it starts
        self._update_worker(
            mode=self.sidebar.mode_combo.currentText(),
            mirror_bottom=self.sidebar.mirror_check.isChecked(),
            track_age_seconds=TRACK_AGE_PRESETS[DEFAULT_TRACK_AGE],
            show_boxes=self.sidebar.show_boxes_check.isChecked(),
            show_trails=self.sidebar.show_trails_check.isChecked(),
        )

        self.worker.start()
        self.sidebar.set_running_state(True)

    def stop_worker(self):
        if self.worker is None:
            return
        self.worker.stop()
        self.worker.wait(3000)
        self.worker = None
        self.sidebar.set_running_state(False)

    def _on_worker_stopped(self):
        self.sidebar.set_running_state(False)

    def _on_worker_error(self, message: str):
        self.top_bar.menu_btn.setText("☰ Menu")  # no-op, keeps flake happy
        print(f"[VideoWorker error] {message}", file=sys.stderr)
        self.stop_worker()

    def _on_clear_clicked(self):
        if self.worker is not None:
            self.worker.request_clear_trails()

    def _update_worker(self, **kwargs):
        if self.worker is not None:
            self.worker.update_settings(**kwargs)

    def closeEvent(self, event):
        self.stop_worker()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
