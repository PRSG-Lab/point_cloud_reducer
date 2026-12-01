import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import math
import json
import shutil
import time
from pathlib import Path
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from pcreducer.gui import MainWindow, TextSettingsDialog, PreviewDialog
from pcreducer.contracts import TextOptions

@pytest.fixture(autouse=True)
def diagnostic_logs(tmp_path, monkeypatch):
    monkeypatch.setenv("PCR_LOG_DIR", str(tmp_path / "logs"))

@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])

@pytest.fixture
def window(app, monkeypatch):
    w = MainWindow()
    monkeypatch.setattr(w, "_run_next", lambda: None)
    yield w
    w._temp.cleanup()
    w.deleteLater()

def test_files_and_individual_text_mapping(window, tmp_path):
    first = tmp_path / "측량 A.xyz"; first.write_text("1 2 3 4\n", encoding="utf-8")
    second = tmp_path / "B.csv"; second.write_text("3,2,1\n", encoding="utf-8")
    window.add_files([str(first), str(first), str(second)])
    assert window.table.rowCount() == 2
    assert len(window.action_queue) == 2
    window.text_options[str(first)] = TextOptions(x_col=1, y_col=2, z_col=3)
    assert window._make_job(str(first)).text.x_col == 1
    assert window._make_job(str(second)).text.x_col == 0
    window.table.selectRow(0)
    window._remove_selected()
    assert window.files == [str(second)]

def test_info_updates_target_and_preserves_output_state(window, tmp_path):
    path = tmp_path / "sample.xyz"; path.write_text("1 2 3\n")
    window.add_files([str(path)])
    window._handle_event({"type": "info", "file": str(path), "info": {"format": "xyz", "count": 103}})
    assert window.table.item(0, 3).text() == "10"
    window.n_spin.setValue(4)
    assert window.table.item(0, 3).text() == "25"
    window._handle_event({"type": "result", "file": str(path), "status": "success", "count": 103,
                          "kept": 24, "target": 25, "radius": 0.3, "error_ratio": .04, "output": "out.xyz"})
    assert window.table.item(0, 4).text() == "24"
    assert window.table.item(0, 5).text() == "완료"
    assert window.results[str(path)]["output"] == "out.xyz"

def test_distance_validation_and_units(window, tmp_path):
    window.output_edit.setText(str(tmp_path))
    window.distance_mode.setChecked(True)
    window.radius_edit.setText("NaN")
    with pytest.raises(ValueError): window._make_job("a.xyz")
    window.radius_edit.setText("0")
    with pytest.raises(ValueError): window._make_job("a.xyz")
    window.radius_edit.setText("0.125")
    window.cartesian_check.setChecked(True)
    window.text_options["a.xyz"] = TextOptions()
    j = window._make_job("a.xyz")
    assert j.mode == "distance" and j.radius == .125
    assert j.confirm_cartesian and j.confirm_z_unit
    assert not j.allow_target_miss

def test_target_miss_is_not_silently_saved(window, tmp_path):
    path = tmp_path / "a.xyz"; path.write_text("1 2 3\n")
    window.add_files([str(path)])
    window._handle_event({"type": "result", "file": str(path), "status": "target_missed",
                          "kept": 12, "target": 10, "radius": 1., "error_ratio": .2,
                          "pending_report": "pending.json"})
    assert len(window.pending_results) == 1
    assert "저장 대기" in window.table.item(0, 5).text()
    assert not any(a["kind"] == "finalize" for a in window.action_queue)

def test_text_dialog_maps_one_based_columns(app, tmp_path):
    path = tmp_path / "input.csv"; path.write_text("label,x,y,z\na,1,2,3\n")
    dialog = TextSettingsDialog(str(path), TextOptions(delimiter="comma", header_lines=1, x_col=1, y_col=2, z_col=3))
    assert [s.value() for s in dialog.columns] == [2, 3, 4]
    assert dialog.options() == TextOptions(delimiter="comma", header_lines=1, x_col=1, y_col=2, z_col=3)
    dialog.deleteLater()

def test_preview_uses_shared_bounds(app):
    d = PreviewDialog({"points": [[0, 0, 0], [10, 20, 30]]}, {"points": [[5, 10, 20]]})
    assert d.canvases[0].bounds == d.canvases[1].bounds == (0, 10, 0, 20)
    d.axis_combo.setCurrentIndex(1)
    assert d.canvases[0].bounds == (0, 10, 0, 30)
    d.deleteLater()


def wait_idle(app, window, seconds=30):
    limit = time.monotonic() + seconds
    while time.monotonic() < limit:
        app.processEvents()
        if window.process is None and not window.action_queue:
            app.processEvents()
            return
        time.sleep(.01)
    if window.process:
        window.process.kill()
        window.process.waitForFinished(3000)
    raise AssertionError(f"GUI worker timed out: {window.log.toPlainText()}")


def test_real_qprocess_inspect_reduce_and_preview(app, tmp_path, monkeypatch):
    # Exercise the same JSON-lines / QProcess flow used by a person clicking Run.
    w = MainWindow()
    monkeypatch.setattr(w, "_offer_pending", lambda: None)
    source = tmp_path / "공간 점군.xyz"
    original = [f"{x/10:.1f} {y/10:.1f} 0 attribute_{x}_{y}\n"
                for x in range(18) for y in range(18)]
    source.write_text("".join(original), encoding="utf-8")
    w.add_files([str(source)])
    wait_idle(app, w)
    key = str(source.resolve())
    assert w.infos[key]["count"] == 324, w.log.toPlainText()
    assert w.table.item(0, 2).text() == "324"
    w.output_edit.setText(str(tmp_path / "output"))
    w.distance_mode.setChecked(True)
    w.radius_edit.setText("0.25")
    # Missing coordinate metadata uses the visible default unit without a
    # separate confirmation; exercise the actual default GUI job settings.
    w._start_batch()
    wait_idle(app, w)
    result = w.results[key]
    assert result["status"] == "success", w.log.toPlainText()
    output = Path(result["output"])
    lines = output.read_text(encoding="utf-8").splitlines(keepends=True)
    assert 1 < len(lines) < len(original)
    assert set(lines).issubset(set(original))
    assert w.table.item(0, 5).text() == "완료"
    w.action_queue.append({"kind": "preview", "path": str(output),
                           "args": ["--preview", str(output), "--text-json", "{}"]})
    w._run_next()
    wait_idle(app, w)
    assert len(w._preview_data[str(output)]["points"]) == len(lines)
    assert w.process is None
    w.close(); w.deleteLater()


def test_real_qprocess_pending_finalize(app, tmp_path, monkeypatch):
    w = MainWindow()
    # Avoid a modal decision in the test, then explicitly exercise Save Current.
    monkeypatch.setattr(w, "_offer_pending", lambda: None)
    source = tmp_path / "duplicates.xyz"
    source.write_text("".join(f"0 0 0 label_{i}\n" for i in range(30)), encoding="utf-8")
    w.add_files([str(source)])
    wait_idle(app, w)
    key = str(source.resolve())
    w.output_edit.setText(str(tmp_path / "pending-output"))
    w.cartesian_check.setChecked(True)
    w.n_spin.setValue(2); w.trials_spin.setValue(1)
    w._start_batch()
    wait_idle(app, w)
    pending = w.results[key]
    assert pending["status"] == "target_missed", w.log.toPlainText()
    assert pending["kept"] == 1 and pending["target"] == 15
    assert not pending.get("output")
    report = Path(pending["pending_report"])
    assert report.exists()
    w.pending_results.clear()
    w.action_queue.append({"kind": "finalize", "path": key,
                           "args": ["--finalize", str(report)]})
    w._run_next()
    wait_idle(app, w)
    result = w.results[key]
    assert result["status"] == "success", w.log.toPlainText()
    assert Path(result["output"]).is_file()
    assert not report.exists()
    assert w.table.item(0, 5).text() == "완료"
    w.close(); w.deleteLater()


def test_real_batch_recovers_when_control_directory_disappears(app, tmp_path, monkeypatch):
    w = MainWindow()
    monkeypatch.setattr(w, "_offer_pending", lambda: None)
    source = tmp_path / "source.xyz"
    source.write_text("".join(f"{x*.1:.2f} {y*.1:.2f} 0 label_{x}_{y}\n"
                              for x in range(12) for y in range(12)), encoding="utf-8")
    w.add_files([str(source)])
    wait_idle(app, w)
    w.output_edit.setText(str(tmp_path / "output"))
    w.distance_mode.setChecked(True); w.radius_edit.setText("0.25")
    directory = Path(w._temp.name)
    original_cancel_path = w._cancel_file
    shutil.rmtree(directory)
    w._start_batch()
    wait_idle(app, w)
    result = w.results[str(source.resolve())]
    assert result["status"] == "success", w.log.toPlainText()
    assert Path(result["output"]).is_file()
    assert directory.is_dir()
    assert w._cancel_file == original_cancel_path
    request = json.loads((directory / "jobs.json").read_text(encoding="utf-8"))
    assert request["jobs"][0]["cancel_file"] == str(original_cancel_path)
    w.close(); w.deleteLater()


def test_cancel_recreates_missing_control_directory_at_same_path(window):
    # The running worker already knows this path from its job config. Creating
    # a different temporary directory would make the cancellation ineffective.
    expected_flag = window._cancel_file
    shutil.rmtree(window._temp.name)
    window.process = object()
    window.current_action = {"kind": "batch"}
    try:
        window._cancel()
        assert expected_flag.is_file()
        assert window._cancel_file == expected_flag
        assert window._batch_cancelled
        assert not window.cancel_button.isEnabled()
    finally:
        window.process = None


def test_close_prevents_queued_worker_from_starting_after_temp_cleanup(app):
    w = MainWindow()
    w.action_queue.append({"kind": "inspect", "path": "no-longer-needed.xyz",
                           "args": ["--inspect", "no-longer-needed.xyz"]})
    directory = Path(w._temp.name)
    w.close()
    # _finished schedules this callback with singleShot(0), so it may already
    # be queued when the user closes an idle window between workers.
    w._run_next()
    assert w.process is None
    assert not w.action_queue
    assert not directory.exists()
    w.deleteLater()


def test_worker_error_shows_persistent_diagnostic_log(window, tmp_path):
    from pcreducer.diagnostics import get_log_path
    window._handle_event({"type": "result", "status": "error", "file": "missing.xyz",
                          "error_type": "FileNotFoundError", "phase": "inspect",
                          "message": "입력 파일을 찾을 수 없습니다.", "traceback": "FileNotFoundError: missing.xyz"})
    log_path = get_log_path()
    assert log_path and Path(log_path).is_file()
    assert "진단 로그:" in window.log.toPlainText()
    assert log_path in window.log.toPlainText()
