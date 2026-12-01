"""Native Qt interface. All point-cloud processing is performed in a worker process."""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unicodedata
from collections import deque
from dataclasses import asdict
from pathlib import Path

from PySide6.QtCore import Qt, QProcess, QProcessEnvironment, QTimer, QElapsedTimer, QPointF, QRectF
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF, QFont, QDesktopServices
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QPushButton, QLabel, QTableWidget, QTableWidgetItem, QHeaderView,
    QFileDialog, QMessageBox, QGroupBox, QRadioButton, QSpinBox, QLineEdit,
    QComboBox, QCheckBox, QProgressBar, QPlainTextEdit, QDialog,
    QDialogButtonBox, QAbstractItemView, QSplitter, QDoubleSpinBox,
)

from .contracts import JobConfig, TextOptions
from .diagnostics import get_log_path, install_exception_hook, log_event, log_exception
from . import __version__

EXTENSIONS = {".ply", ".las", ".laz", ".xyz", ".txt", ".csv"}
TEXT_EXTENSIONS = {".xyz", ".txt", ".csv"}
STYLE = """
QMainWindow, QDialog { background: #f3f6f8; }
QWidget { color: #203443; font-size: 13px; }
QGroupBox { background: #ffffff; border: 1px solid #d5dfe6; border-radius: 7px;
            margin-top: 12px; padding: 17px 12px 11px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 13px; padding: 0 5px; }
QPushButton { padding: 7px 13px; border: 1px solid #bccbd5; border-radius: 5px;
              background: #ffffff; min-height: 20px; }
QPushButton:hover { background: #eaf1f6; border-color: #7394a8; }
QPushButton:disabled { color: #9ba8b1; background: #f0f3f5; border-color: #dce3e8; }
QPushButton#primary { color: #ffffff; background: #245b78; border-color: #245b78;
                     font-weight: 600; min-width: 100px; }
QPushButton#primary:hover { background: #174963; }
QPushButton#primary:disabled { background: #9eb3c0; border-color: #9eb3c0; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background: white; border: 1px solid #bfccd6;
                    border-radius: 4px; padding: 5px 7px; min-height: 20px; }
QTableWidget { background: #ffffff; alternate-background-color: #f4f7f9;
               border: 1px solid #ced9e1; gridline-color: #e2e8ed;
               selection-background-color: #d5e7f2; selection-color: #16384e; }
QHeaderView::section { background: #e7eef3; border: none; border-right: 1px solid #d3dee6;
                       padding: 8px; font-weight: 600; }
QPlainTextEdit { background: #ffffff; border: 1px solid #d2dde5; border-radius: 4px; }
QProgressBar { background: #e2eaf0; border: none; border-radius: 4px; height: 16px;
               text-align: center; }
QProgressBar::chunk { background: #3f86a6; border-radius: 4px; }
QCheckBox, QRadioButton { spacing: 7px; }
QLabel#muted { color: #657b8a; }
QLabel#title { color: #173e56; font-size: 23px; font-weight: 700; }
"""


class FileTable(QTableWidget):
    """File drop target, with callbacks supplied by the window."""
    def __init__(self, parent=None):
        super().__init__(0, 6, parent)
        self.files_dropped = None
        self.setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DropOnly)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        if event.mimeData().hasUrls() and self.files_dropped:
            self.files_dropped([u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()])
            event.acceptProposedAction()


class TextSettingsDialog(QDialog):
    def __init__(self, path: str, options: TextOptions, parent=None):
        super().__init__(parent)
        self.setWindowTitle("텍스트 파일의 좌표 열")
        self.resize(840, 550)
        v = QVBoxLayout(self)
        v.addWidget(QLabel(Path(path).name))
        note = QLabel("아래 미리보기에서 구분자와 X/Y/Z 열을 확인하세요. 열 번호는 1부터 시작합니다.")
        note.setWordWrap(True)
        v.addWidget(note)
        form = QGridLayout()
        self.delimiter = QComboBox()
        for text, key in [("자동", "auto"), ("공백", "whitespace"), ("탭", "tab"), ("쉼표 CSV", "comma")]:
            self.delimiter.addItem(text, key)
        self.delimiter.setCurrentIndex(max(0, self.delimiter.findData(options.delimiter)))
        self.header = QSpinBox(); self.header.setRange(0, 1000000); self.header.setValue(options.header_lines)
        self.columns = []
        for c in [options.x_col, options.y_col, options.z_col]:
            s = QSpinBox(); s.setRange(1, 10000); s.setValue(c + 1); self.columns.append(s)
        self.comment = QLineEdit(options.comment)
        fields = [("구분자", self.delimiter), ("건너뛸 헤더 행", self.header), ("X 열", self.columns[0]),
                  ("Y 열", self.columns[1]), ("Z 열", self.columns[2]), ("주석 시작 문자", self.comment)]
        for i, (label, widget) in enumerate(fields):
            form.addWidget(QLabel(label), i // 3 * 2, i % 3)
            form.addWidget(widget, i // 3 * 2 + 1, i % 3)
        v.addLayout(form)
        preview = QPlainTextEdit(); preview.setReadOnly(True)
        preview.setFont(QFont("Menlo" if sys.platform == "darwin" else "Consolas", 11))
        try:
            # Only a bounded header read; full parsing happens in the worker.
            with open(path, "rb") as f:
                head = f.read(16384)
            lines = head.decode("utf-8-sig", errors="replace").splitlines()[:25]
            preview.setPlainText("\n".join(f"{i + 1:>3}  {line}" for i, line in enumerate(lines)))
        except OSError as e:
            preview.setPlainText(str(e))
        v.addWidget(preview, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("적용 후 재분석")
        buttons.button(QDialogButtonBox.Cancel).setText("취소")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        v.addWidget(buttons)

    def _accept(self):
        if len({s.value() for s in self.columns}) != 3:
            QMessageBox.warning(self, "좌표 열 확인", "X, Y, Z에는 서로 다른 열을 지정하세요.")
            return
        self.accept()

    def options(self):
        return TextOptions(self.delimiter.currentData(), self.header.value(),
                           *(s.value() - 1 for s in self.columns), self.comment.text())


class ProjectionCanvas(QWidget):
    def __init__(self, title, parent=None):
        super().__init__(parent)
        self.title = title
        self.points = []
        self.axes = (0, 1)
        self.bounds = (0., 1., 0., 1.)
        self.setMinimumSize(320, 330)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.fillRect(self.rect(), QColor("#102a3a"))
        painter.setPen(QColor("#d6e6ef"))
        painter.drawText(16, 25, self.title)
        rect = QRectF(26, 44, max(1, self.width() - 52), max(1, self.height() - 73))
        x0, x1, y0, y1 = self.bounds
        dx, dy = max(x1-x0, 1e-12), max(y1-y0, 1e-12)
        scale = min(rect.width()/dx, rect.height()/dy)
        ox = rect.center().x() - dx*scale/2
        oy = rect.center().y() + dy*scale/2
        painter.setPen(QPen(QColor("#6fc4e6"), 1.8))
        ax, ay = self.axes
        polygon = QPolygonF([QPointF(ox+(p[ax]-x0)*scale, oy-(p[ay]-y0)*scale)
                             for p in self.points if len(p) >= 3])
        if polygon:
            painter.drawPoints(polygon)
        painter.setPen(QColor("#a9becb"))
        painter.drawText(16, self.height()-10, f"표시 표본 {len(self.points):,}점")
        painter.end()


class PreviewDialog(QDialog):
    def __init__(self, source, reduced=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("점군 미리보기")
        self.resize(1030, 580)
        v = QVBoxLayout(self)
        row = QHBoxLayout()
        self.axis_combo = QComboBox()
        self.axis_combo.addItems(["XY 평면", "XZ 평면", "YZ 평면"])
        row.addWidget(QLabel("투영 방향")); row.addWidget(self.axis_combo); row.addStretch()
        v.addLayout(row)
        self.canvases = []
        plots = QHBoxLayout()
        for title, data in [("원본", source), ("축소 결과", reduced)]:
            if data is None:
                continue
            canvas = ProjectionCanvas(title)
            canvas.points = data.get("points", [])
            self.canvases.append(canvas)
            plots.addWidget(canvas)
        v.addLayout(plots, 1)
        label = QLabel("표시용 표본을 같은 범위와 축척으로 비교합니다. 화면 표본은 전체 점군의 간격 검증 결과가 아닙니다.")
        label.setWordWrap(True)
        v.addWidget(label)
        self.axis_combo.currentIndexChanged.connect(self._update_projection)
        self._update_projection()
        close = QDialogButtonBox(QDialogButtonBox.Close)
        close.button(QDialogButtonBox.Close).setText("닫기")
        close.rejected.connect(self.reject)
        v.addWidget(close)

    def _update_projection(self, *_):
        axes = [(0, 1), (0, 2), (1, 2)][self.axis_combo.currentIndex()]
        points = [p for c in self.canvases for p in c.points if len(p) >= 3]
        if points:
            xs = [p[axes[0]] for p in points]; ys = [p[axes[1]] for p in points]
            bounds = (min(xs), max(xs), min(ys), max(ys))
        else:
            bounds = (0, 1, 0, 1)
        for c in self.canvases:
            c.axes = axes; c.bounds = bounds; c.update()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Point Cloud Reducer {__version__}")
        self.resize(1180, 850)
        self.setMinimumSize(970, 730)
        self.files = []
        self.infos = {}
        self.text_options = {}
        self.results = {}
        self.pending_results = deque()
        self.action_queue = deque()
        self.process = None
        self.current_action = None
        self.stdout_buffer = bytearray()
        self.stderr_buffer = bytearray()
        self._got_terminal = False
        self._temp = tempfile.TemporaryDirectory(prefix="point-cloud-reducer-")
        self._cancel_file = Path(self._temp.name) / "cancel"
        self._batch_cancelled = False
        self._closing = False
        self._preview_data = {}
        self._preview_source = None
        self._elapsed = QElapsedTimer()
        self._clock = QTimer(self)
        self._clock.setInterval(1000)
        self._clock.timeout.connect(self._update_elapsed)
        self._build_ui()
        self.setAcceptDrops(True)
        self._set_busy(False)

    def _build_ui(self):
        body = QWidget(); self.setCentralWidget(body)
        v = QVBoxLayout(body); v.setContentsMargins(20, 16, 20, 14); v.setSpacing(10)
        title = QLabel("Point Cloud 공간 균일 축소"); title.setObjectName("title")
        subtitle = QLabel("원본 점의 좌표와 속성을 유지하면서, 남은 점 사이의 최소간격을 확보합니다.")
        subtitle.setObjectName("muted")
        v.addWidget(title); v.addWidget(subtitle)
        buttons = QHBoxLayout()
        self.add_button = QPushButton("파일 추가")
        self.remove_button = QPushButton("선택 제거")
        self.inspect_button = QPushButton("다시 분석")
        self.text_button = QPushButton("텍스트 열 설정")
        self.preview_button = QPushButton("전후 미리보기")
        for b in [self.add_button, self.remove_button, self.inspect_button, self.text_button, self.preview_button]:
            buttons.addWidget(b)
        buttons.addStretch()
        v.addLayout(buttons)
        self.add_button.clicked.connect(self._choose_files)
        self.remove_button.clicked.connect(self._remove_selected)
        self.inspect_button.clicked.connect(self._reinspect_selected)
        self.text_button.clicked.connect(self._edit_text)
        self.preview_button.clicked.connect(self._preview_selected)

        self.table = FileTable()
        self.table.setHorizontalHeaderLabels(["처리", "파일명", "입력 점 수", "목표 점 수", "결과 점 수", "상태"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(36)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        for col in [2, 3, 4]: header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.Stretch)
        self.table.files_dropped = self.add_files
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.table.itemDoubleClicked.connect(lambda *_: self._show_details())
        self.table.setMinimumHeight(150)
        v.addWidget(self.table, 2)
        self.file_note = QLabel("PLY · LAS · LAZ · XYZ · TXT · CSV 파일을 추가하거나 끌어 놓으세요.")
        self.file_note.setWordWrap(True); self.file_note.setObjectName("muted")
        v.addWidget(self.file_note)

        settings = QHBoxLayout()
        sampling = QGroupBox("축소 설정")
        sg = QGridLayout(sampling)
        self.ratio_mode = QRadioButton("1/n 목표로 공간 간격 자동 결정"); self.ratio_mode.setChecked(True)
        self.distance_mode = QRadioButton("최소거리 직접 입력")
        self.n_spin = QSpinBox(); self.n_spin.setRange(1, 1000000000); self.n_spin.setValue(10)
        self.n_spin.setPrefix("n = "); self.n_spin.setGroupSeparatorShown(True)
        self.radius_edit = QLineEdit("1.0"); self.radius_edit.setPlaceholderText("예: 0.5 또는 1e-3")
        self.tolerance_spin = QDoubleSpinBox(); self.tolerance_spin.setRange(0, 50)
        self.tolerance_spin.setDecimals(1); self.tolerance_spin.setValue(5); self.tolerance_spin.setSuffix(" %")
        sg.addWidget(self.ratio_mode, 0, 0, 1, 3)
        sg.addWidget(self.n_spin, 1, 0)
        sg.addWidget(QLabel("목표 개수 허용오차"), 1, 1); sg.addWidget(self.tolerance_spin, 1, 2)
        sg.addWidget(self.distance_mode, 2, 0); sg.addWidget(self.radius_edit, 2, 1, 1, 2)
        warning = QLabel("공간 간격을 우선합니다. 실제 점 개수는 목표와 다를 수 있습니다.")
        warning.setWordWrap(True); warning.setObjectName("muted")
        sg.addWidget(warning, 3, 0, 1, 3)
        settings.addWidget(sampling, 5)

        units = QGroupBox("좌표와 단위")
        ug = QVBoxLayout(units)
        ur = QHBoxLayout(); ur.addWidget(QLabel("3D 거리 기준 · 좌표 단위"))
        self.unit_combo = QComboBox()
        for name, value in [("미터 m", "m"), ("국제 피트 ft", "ft"), ("US survey foot", "us-ft"), ("사용자 단위", "custom")]:
            self.unit_combo.addItem(name, value)
        ur.addWidget(self.unit_combo); ug.addLayout(ur)
        self.cartesian_check = QCheckBox("CRS 정보가 없으면 선택한 단위의 직교좌표로 처리")
        self.z_check = QCheckBox("Z 단위 정보가 없으면 선택한 단위를 적용")
        self.cartesian_check.setChecked(True)
        self.z_check.setChecked(True)
        ug.addWidget(self.cartesian_check); ug.addWidget(self.z_check)
        unote = QLabel("단위 정보가 없을 때의 기본값은 미터입니다. 다른 단위라면 변경하세요. 경위도 각도 좌표는 지원하지 않습니다.")
        unote.setObjectName("muted"); unote.setWordWrap(True); ug.addWidget(unote)
        settings.addWidget(units, 5)
        v.addLayout(settings)

        advanced_row = QHBoxLayout()
        self.advanced_check = QCheckBox("고급 설정")
        advanced_row.addWidget(self.advanced_check); advanced_row.addStretch()
        v.addLayout(advanced_row)
        self.advanced = QWidget()
        ag = QGridLayout(self.advanced); ag.setContentsMargins(0, 0, 0, 0)
        self.memory_spin = QSpinBox(); self.memory_spin.setRange(256, 131072); self.memory_spin.setValue(2048); self.memory_spin.setSuffix(" MB")
        self.trials_spin = QSpinBox(); self.trials_spin.setRange(1, 50); self.trials_spin.setValue(12)
        self.chunk_spin = QSpinBox(); self.chunk_spin.setRange(1000, 1000000); self.chunk_spin.setSingleStep(10000); self.chunk_spin.setValue(100000)
        self.seed_spin = QSpinBox(); self.seed_spin.setRange(0, 2147483647); self.seed_spin.setValue(42)
        for i, (label, widget) in enumerate([("메모리 예산", self.memory_spin), ("최대 거리 후보", self.trials_spin),
                                              ("읽기 청크 점 수", self.chunk_spin), ("재현 seed", self.seed_spin)]):
            ag.addWidget(QLabel(label), 0, i); ag.addWidget(widget, 1, i)
        self.advanced.setVisible(False)
        self.advanced_check.toggled.connect(self.advanced.setVisible)
        v.addWidget(self.advanced)

        output = QHBoxLayout()
        output.addWidget(QLabel("출력 폴더"))
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("원본을 보존하고 이 폴더에 별도 저장")
        output.addWidget(self.output_edit, 1)
        self.output_button = QPushButton("찾아보기"); output.addWidget(self.output_button)
        output.addWidget(QLabel("출력 형식"))
        self.format_combo = QComboBox()
        for label, key in [("원본 형식", "same"), ("LAS", "las"), ("LAZ", "laz")]: self.format_combo.addItem(label, key)
        output.addWidget(self.format_combo)
        self.output_button.clicked.connect(self._choose_output)
        v.addLayout(output)

        progress_row = QHBoxLayout()
        self.progress = QProgressBar(); self.progress.setRange(0, 1000); self.progress.setValue(0)
        self.progress.setFormat("%p%")
        progress_row.addWidget(self.progress, 1)
        self.run_button = QPushButton("축소 실행"); self.run_button.setObjectName("primary")
        self.cancel_button = QPushButton("취소")
        self.open_button = QPushButton("출력 폴더 열기")
        progress_row.addWidget(self.run_button); progress_row.addWidget(self.cancel_button); progress_row.addWidget(self.open_button)
        v.addLayout(progress_row)
        self.status_label = QLabel("준비됨")
        self.status_label.setWordWrap(True)
        status_row = QHBoxLayout()
        status_row.addWidget(self.status_label, 1)
        self.elapsed_label = QLabel("경과 00:00")
        self.elapsed_label.setObjectName("muted")
        status_row.addWidget(self.elapsed_label)
        v.addLayout(status_row)
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(1000)
        self.log.setMinimumHeight(70); self.log.setMaximumHeight(120)
        v.addWidget(self.log, 1)
        self.run_button.clicked.connect(self._start_batch)
        self.cancel_button.clicked.connect(self._cancel)
        self.open_button.clicked.connect(self._open_output)
        self.ratio_mode.toggled.connect(self._mode_changed)
        self.n_spin.valueChanged.connect(self._refresh_targets)
        self._mode_changed()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and self.process is None:
            event.acceptProposedAction()

    def dropEvent(self, event):
        if self.process is None:
            self.add_files([u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()])
            event.acceptProposedAction()

    def _mode_changed(self, *_):
        ratio = self.ratio_mode.isChecked()
        self.n_spin.setEnabled(ratio and self.process is None)
        self.tolerance_spin.setEnabled(ratio and self.process is None)
        self.radius_edit.setEnabled(not ratio and self.process is None)
        self._refresh_targets()

    def _set_busy(self, busy):
        for w in [self.add_button, self.remove_button, self.inspect_button, self.text_button,
                  self.preview_button, self.ratio_mode, self.distance_mode, self.unit_combo,
                  self.cartesian_check, self.z_check, self.output_edit, self.output_button,
                  self.format_combo, self.advanced, self.advanced_check]:
            w.setEnabled(not busy)
        self.run_button.setEnabled(not busy and bool(self.files))
        self.cancel_button.setEnabled(busy)
        self.table.setEnabled(not busy)
        self._mode_changed()

    def _choose_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "점군 파일 선택", "", "Point clouds (*.ply *.las *.laz *.xyz *.txt *.csv);;모든 파일 (*)")
        self.add_files(files)

    def add_files(self, paths):
        if self.process is not None:
            return
        added = []
        for raw in paths:
            if not raw:
                continue
            path = str(Path(raw).expanduser().resolve())
            if sys.platform == "darwin":
                path = unicodedata.normalize("NFC", path)
            if path in self.files:
                continue
            if not Path(path).is_file() or Path(path).suffix.lower() not in EXTENSIONS:
                self.log.appendPlainText(f"지원하는 점군 파일이 아닙니다: {raw}")
                continue
            self.files.append(path); self.text_options[path] = TextOptions()
            row = self.table.rowCount(); self.table.insertRow(row)
            check = QTableWidgetItem()
            check.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            check.setCheckState(Qt.Checked)
            self.table.setItem(row, 0, check)
            for col, value in enumerate([Path(path).name, "—", "—", "—", "분석 대기"], 1):
                item = QTableWidgetItem(value)
                item.setToolTip(path)
                if col in [2, 3, 4]: item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(row, col, item)
            added.append(path)
        if added and not self.output_edit.text():
            self.output_edit.setText(str(Path(added[0]).parent / "reduced"))
        for path in added:
            self._enqueue_inspect(path)
        if added:
            self.table.selectRow(self.files.index(added[0]))
        self._run_next()
        self._set_busy(self.process is not None)

    def _selected_path(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return self.files[rows[0]] if rows else None

    def _remove_selected(self):
        for row in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            path = self.files.pop(row)
            self.infos.pop(path, None); self.results.pop(path, None); self.text_options.pop(path, None)
            self.table.removeRow(row)
        self._set_busy(False)

    def _enqueue_inspect(self, path):
        self.action_queue.append({"kind": "inspect", "path": path,
                                  "args": ["--inspect", path, "--text-json", json.dumps(asdict(self.text_options[path]))]})

    def _reinspect_selected(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}) or list(range(len(self.files)))
        for row in rows: self._enqueue_inspect(self.files[row])
        self._run_next()

    def _edit_text(self):
        path = self._selected_path()
        if not path or Path(path).suffix.lower() not in TEXT_EXTENSIONS:
            QMessageBox.information(self, "텍스트 열 설정", "XYZ, TXT 또는 CSV 파일을 선택하세요.")
            return
        dialog = TextSettingsDialog(path, self.text_options[path], self)
        if dialog.exec() == QDialog.Accepted:
            self.text_options[path] = dialog.options(); self.infos.pop(path, None)
            self.results.pop(path, None)
            self._enqueue_inspect(path); self._run_next()

    def _selection_changed(self):
        path = self._selected_path()
        if path is None:
            return
        info = self.infos.get(path, {})
        parts = [path]
        if info:
            parts.append(f"{info.get('format', '')} · {info.get('count', 0):,}점 · XY: {info.get('horizontal_unit') or '미확인'} · Z: {info.get('vertical_unit') or '미확인'}")
        result = self.results.get(path)
        if result:
            parts.append(self._result_summary(result))
        self.file_note.setText("\n".join(parts))

    def _show_details(self):
        path = self._selected_path()
        if not path:
            return
        info = self.infos.get(path, {})
        data = {"입력": info, "결과": self.results.get(path, {}), "텍스트 설정": asdict(self.text_options[path])}
        dialog = QDialog(self); dialog.setWindowTitle("파일 점검 상세"); dialog.resize(850, 550)
        layout = QVBoxLayout(dialog); view = QPlainTextEdit(); view.setReadOnly(True)
        view.setPlainText(json.dumps(data, ensure_ascii=False, indent=2)); layout.addWidget(view)
        buttons = QDialogButtonBox(QDialogButtonBox.Close); buttons.rejected.connect(dialog.reject); layout.addWidget(buttons)
        dialog.exec()

    def _refresh_targets(self, *_):
        for row, path in enumerate(self.files):
            info = self.infos.get(path)
            if not info: continue
            n = int(info.get("count", 0))
            value = f"{max(1, n // self.n_spin.value()):,}" if self.ratio_mode.isChecked() and n > 0 else "거리 기준"
            self.table.item(row, 3).setText(value)

    def _choose_output(self):
        folder = QFileDialog.getExistingDirectory(self, "출력 폴더", self.output_edit.text())
        if folder: self.output_edit.setText(folder)

    def _make_job(self, path):
        radius = float(self.radius_edit.text()) if self.distance_mode.isChecked() else 1.0
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("최소거리는 유한한 양수로 입력하세요.")
        folder = self.output_edit.text().strip()
        if not folder:
            raise ValueError("출력 폴더를 선택하세요.")
        return JobConfig(input_path=path, output_dir=str(Path(folder).expanduser().absolute()),
                         mode="ratio" if self.ratio_mode.isChecked() else "distance",
                         n=self.n_spin.value(), radius=radius, tolerance=self.tolerance_spin.value()/100,
                         max_trials=self.trials_spin.value(), memory_mb=self.memory_spin.value(),
                         chunk_points=self.chunk_spin.value(), seed=self.seed_spin.value(),
                         unit=self.unit_combo.currentData(), confirm_cartesian=self.cartesian_check.isChecked(),
                         confirm_z_unit=self.z_check.isChecked() or self.cartesian_check.isChecked(),
                         output_format=self.format_combo.currentData(), text=self.text_options[path],
                         cancel_file=str(self._cancel_file))

    def _ensure_temp_dir(self):
        directory = Path(self._temp.name)
        if not directory.is_dir():
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            log_event({"type": "warning", "phase": "gui_temp", "file": str(directory),
                       "message": "삭제된 작업 설정 임시 폴더를 복구했습니다."})
        return directory

    def _show_log_path(self, event=None):
        path = (event or {}).get("log_file") or get_log_path()
        if path:
            self.log.appendPlainText(f"진단 로그: {path}")

    def _start_batch(self):
        if self.process is not None or self._closing:
            return
        paths = [p for i, p in enumerate(self.files) if self.table.item(i, 0).checkState() == Qt.Checked]
        if not paths:
            QMessageBox.information(self, "처리 파일", "처리할 파일을 하나 이상 체크하세요.")
            return
        try:
            jobs = [asdict(self._make_job(p)) for p in paths]
        except (ValueError, TypeError) as e:
            QMessageBox.warning(self, "설정 확인", str(e)); return
        try:
            config = self._ensure_temp_dir() / "jobs.json"
            self._cancel_file.unlink(missing_ok=True)
            config.write_text(json.dumps({"jobs": jobs}, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as error:
            log_exception("GUI 작업 설정 저장")
            message = f"작업 설정을 저장하지 못했습니다: {error}"
            self.log.appendPlainText(message); self.status_label.setText(message)
            self._show_log_path()
            return
        self._batch_cancelled = False
        self.progress.setValue(0)
        for path in paths:
            self._row_status(path, "실행 대기")
            self.results.pop(path, None)
        self.action_queue.append({"kind": "batch", "path": "", "args": ["--config", str(config)]})
        self._run_next()

    def _run_next(self):
        if self.process is not None:
            return
        if self._closing:
            self.action_queue.clear()
            self.close()
            return
        if not self.action_queue:
            self._set_busy(False)
            if self._preview_source is not None:
                source = self._preview_source
                self._preview_source = None
                if source in self._preview_data:
                    output = self.results.get(source, {}).get("output")
                    dialog = PreviewDialog(self._preview_data[source], self._preview_data.get(output), self)
                    dialog.exec()
            if self.pending_results:
                QTimer.singleShot(0, self._offer_pending)
            return
        action = self.action_queue.popleft()
        self.current_action = action; self.stdout_buffer.clear(); self.stderr_buffer.clear()
        self._got_terminal = False
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self._elapsed.start()
        self._clock.start()
        self._update_elapsed()
        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(Path(__file__).resolve().parent.parent))
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUTF8", "1"); env.insert("PYTHONUNBUFFERED", "1")
        self.process.setProcessEnvironment(env)
        self.process.readyReadStandardOutput.connect(self._read_stdout)
        self.process.readyReadStandardError.connect(self._read_stderr)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._process_error)
        self._set_busy(True)
        title = {"inspect": "파일 분석", "batch": "점군 축소", "preview": "미리보기 준비", "finalize": "결과 저장", "discard": "임시 결과 정리"}.get(action["kind"], "처리")
        self.status_label.setText(f"{title} 중… {Path(action.get('path', '')).name}")
        self.process.start(sys.executable, ["-m", "pcreducer.worker", *action["args"]])

    def _update_elapsed(self):
        seconds = max(0, self._elapsed.elapsed() // 1000) if self._elapsed.isValid() else 0
        hours, remaining = divmod(seconds, 3600)
        minutes, seconds = divmod(remaining, 60)
        text = f"{hours:02}:{minutes:02}:{seconds:02}" if hours else f"{minutes:02}:{seconds:02}"
        self.elapsed_label.setText(f"경과 {text}")

    def _read_stdout(self):
        if not self.process: return
        self.stdout_buffer.extend(bytes(self.process.readAllStandardOutput()))
        while b"\n" in self.stdout_buffer:
            line, _, remain = self.stdout_buffer.partition(b"\n")
            self.stdout_buffer = bytearray(remain)
            if not line.strip(): continue
            try:
                event = json.loads(line.decode("utf-8"))
                self._handle_event(event)
            except (ValueError, TypeError, KeyError) as e:
                self.log.appendPlainText(f"Worker 메시지: {line.decode('utf-8', errors='replace')[:500]}")

    def _read_stderr(self):
        if not self.process: return
        data = bytes(self.process.readAllStandardError())
        self.stderr_buffer.extend(data)
        if len(self.stderr_buffer) > 32768:
            self.stderr_buffer = self.stderr_buffer[-32768:]

    def _handle_event(self, event):
        log_event(event)
        kind = event.get("type")
        path = event.get("file") or (self.current_action or {}).get("path", "")
        # macOS QProcess arguments may return decomposed Unicode filenames.
        # Match to the GUI's original path without changing Linux path semantics.
        if sys.platform == "darwin" and path:
            path = unicodedata.normalize("NFC", str(path))
            event = dict(event)
            event["file"] = path
        if kind == "stage":
            message = str(event.get("message", event.get("phase", "처리 중")))
            if event.get("progress") is not None:
                fraction = float(event["progress"])
                self.progress.setRange(0, 1000); self.progress.setValue(round(max(0, min(1, fraction))*1000))
            self.status_label.setText(f"{Path(path).name} · {message}" if path else message)
            self._row_status(path, message)
        elif kind == "info":
            info = event.get("info", {})
            self.infos[path] = info
            self._got_terminal = True
            if path in self.files:
                row = self.files.index(path)
                self.table.item(row, 2).setText(f"{int(info.get('count', 0)):,}")
                note = "경위도 좌표 · 처리 불가" if info.get("is_geographic") else "분석 완료"
                self._row_status(path, note, error=bool(info.get("is_geographic")))
                self._refresh_targets(); self._selection_changed()
            self.log.appendPlainText(f"분석 완료: {Path(path).name} · {int(info.get('count', 0)):,}점")
            for note in info.get("notes", []):
                self.log.appendPlainText(f"{Path(path).name}: {note}")
        elif kind == "preview":
            self._preview_data[path] = event
            self._got_terminal = True
        elif kind == "result":
            self._got_terminal = True
            status = event.get("status", "error")
            if path:
                self.results[path] = event
            self.log.appendPlainText(f"{Path(path).name}: {self._result_summary(event)}")
            if path in self.files:
                row = self.files.index(path)
                if event.get("kept") is not None: self.table.item(row, 4).setText(f"{int(event['kept']):,}")
                if event.get("count") is not None: self.table.item(row, 2).setText(f"{int(event['count']):,}")
                if event.get("target") is not None: self.table.item(row, 3).setText(f"{int(event['target']):,}")
                self._row_status(path, {"success": "완료", "target_missed": "목표 비율 미충족 · 저장 대기", "error": "오류", "cancelled": "취소됨", "discarded": "결과 저장 안 함"}.get(status, status), error=status == "error")
                self.table.item(row, 5).setToolTip(self._result_summary(event))
            if status == "target_missed" and event.get("pending_report"):
                self.pending_results.append(event)
            if status == "success": self.progress.setValue(1000)
            self.status_label.setText(self._result_summary(event))
            if status == "error":
                self._show_log_path(event)
            self._selection_changed()
        elif kind in {"error", "log"}:
            message = str(event.get("message", "알 수 없는 오류"))
            self.log.appendPlainText(message)
            if kind == "error":
                self._got_terminal = True
                self._row_status(path, "오류", error=True)
                self.status_label.setText(message)
                self._show_log_path(event)

    @staticmethod
    def _result_summary(result):
        status = result.get("status", "")
        message = result.get("message", "")
        if status in {"success", "target_missed"}:
            parts = ["완료" if status == "success" else "목표 비율 미충족"]
            if result.get("kept") is not None: parts.append(f"{int(result['kept']):,}점")
            if result.get("radius") is not None: parts.append(f"최소거리 {result['radius']:.8g}")
            if result.get("error_ratio") is not None: parts.append(f"목표 오차 {result['error_ratio']*100:.2f}%")
            archived = result.get("record_audit", {}).get("metadata_audit", {}).get("archived_metadata", [])
            if archived: parts.append(f"부가정보 {len(archived)}개 원문은 보고서에 보관")
            if message: parts.append(str(message))
            return " · ".join(parts)
        return str(message or {"error": "오류", "cancelled": "취소됨", "discarded": "임시 결과를 삭제했습니다."}.get(status, status))

    def _row_status(self, path, text, error=False):
        if path in self.files:
            item = self.table.item(self.files.index(path), 5)
            item.setText(text)
            item.setForeground(QColor("#ad3434" if error else "#254e65"))

    def _process_error(self, error):
        if error == QProcess.FailedToStart:
            self.log.appendPlainText("Worker를 시작하지 못했습니다. Python 실행환경을 확인하세요.")
            log_event({"type": "error", "phase": "worker_start", "file": (self.current_action or {}).get("path", ""),
                       "error_type": "FailedToStart", "message": self.process.errorString() if self.process else "Worker 시작 실패"})
            self._show_log_path()
            # FailedToStart may not deliver finished.
            QTimer.singleShot(0, lambda: self._finished(-1, QProcess.CrashExit) if self.process else None)

    def _finished(self, exit_code, exit_status):
        if self.process is None:
            return
        self._read_stdout(); self._read_stderr()
        if self.stdout_buffer.strip():
            try: self._handle_event(json.loads(self.stdout_buffer.decode("utf-8")))
            except (ValueError, TypeError): pass
        action = self.current_action or {}
        if exit_code != 0 or not self._got_terminal:
            detail = self.stderr_buffer.decode("utf-8", errors="replace").strip()
            if not self._got_terminal:
                msg = "작업을 취소했습니다." if self._batch_cancelled else f"Worker가 결과 없이 종료했습니다 (코드 {exit_code})."
                self.status_label.setText(msg)
                self._row_status(action.get("path", ""), "취소됨" if self._batch_cancelled else "오류", error=not self._batch_cancelled)
            if detail:
                self.log.appendPlainText(detail[-6000:])
                log_event({"type": "error", "phase": action.get("kind", "worker"), "file": action.get("path", ""),
                           "error_type": "WorkerExit", "message": f"Worker 종료 코드 {exit_code}", "traceback": detail})
                self._show_log_path()
        process = self.process; self.process = None; self.current_action = None
        self._clock.stop()
        self._update_elapsed()
        process.deleteLater()
        self._set_busy(False)
        QTimer.singleShot(0, self._run_next)

    def _cancel(self):
        if self.process is None:
            return
        self._batch_cancelled = True
        self.action_queue.clear()
        try:
            self._ensure_temp_dir()
            self._cancel_file.touch()
        except OSError as error:
            log_exception("GUI 취소 요청 저장")
            message = f"취소 요청 파일을 저장하지 못했습니다: {error}"
            self.log.appendPlainText(message); self.status_label.setText(message)
            self._show_log_path()
            if (self.current_action or {}).get("kind") in {"inspect", "preview"}:
                self.process.terminate()
            return
        self.cancel_button.setEnabled(False)
        self.status_label.setText("취소 요청 중… 현재 청크를 정리하고 종료합니다.")
        # Inspection and preview are read-only; they may not use the job cancellation file.
        if (self.current_action or {}).get("kind") in {"inspect", "preview"}:
            self.process.terminate()

    def _offer_pending(self):
        if self.process is not None or not self.pending_results or self._closing:
            return
        event = self.pending_results.popleft()
        box = QMessageBox(self)
        box.setWindowTitle("목표 개수 허용오차를 벗어났습니다")
        box.setIcon(QMessageBox.Information)
        box.setText(f"{Path(event.get('file', '')).name}\n{self._result_summary(event)}")
        box.setInformativeText("공간 간격 검증을 통과한 현재 결과를 저장할 수 있습니다. 저장하지 않으면 임시 결과를 정리합니다.")
        save = box.addButton("현재 결과 저장", QMessageBox.AcceptRole)
        discard = box.addButton("저장하지 않음", QMessageBox.RejectRole)
        box.setDefaultButton(discard)
        box.exec()
        action = "finalize" if box.clickedButton() == save else "discard"
        self.action_queue.append({"kind": action, "path": event.get("file", ""),
                                  "args": [f"--{action}", event["pending_report"]]})
        self._run_next()

    def _preview_selected(self):
        path = self._selected_path()
        if not path:
            return
        self._preview_data = {}; self._preview_source = path
        files = [path]
        output = self.results.get(path, {}).get("output")
        if output and Path(output).exists(): files.append(output)
        for name in files:
            self.action_queue.append({"kind": "preview", "path": name,
                                      "args": ["--preview", name, "--text-json", json.dumps(asdict(self.text_options[path]))]})
        self._run_next()

    def _open_output(self):
        path = self.output_edit.text().strip()
        if path and Path(path).is_dir(): QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def closeEvent(self, event):
        if self.process is not None:
            if not self._closing:
                answer = QMessageBox.question(self, "작업 진행 중", "현재 작업을 취소하고 프로그램을 닫을까요?",
                                              QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
                if answer != QMessageBox.Yes:
                    event.ignore(); return
                self._closing = True
                self._cancel()
            event.ignore()
            return
        # Preserve target-missed reports if the user closes before choosing; they are
        # recoverable through the worker finalize command and listed in the output folder.
        self._closing = True
        self.action_queue.clear()
        self._temp.cleanup()
        event.accept()


def main(argv=None):
    install_exception_hook()
    app = QApplication.instance() or QApplication(sys.argv if argv is None else argv)
    app.setApplicationName("Point Cloud Reducer")
    app.setOrganizationName("PointCloudReducer")
    app.setStyleSheet(STYLE)
    window = MainWindow()
    window.show()
    supplied = list(sys.argv[1:] if argv is None else argv[1:])
    if supplied: QTimer.singleShot(0, lambda: window.add_files(supplied))
    return app.exec()
