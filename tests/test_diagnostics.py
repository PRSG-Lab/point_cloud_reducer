"""Diagnostics must preserve useful failures without exposing point payloads."""
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from pcreducer import diagnostics
from pcreducer.contracts import JobConfig


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def local_logs(tmp_path, monkeypatch):
    monkeypatch.setenv("PCR_LOG_DIR", str(tmp_path / "logs"))
    yield
    if diagnostics._logger is not None:
        for handler in tuple(diagnostics._logger.handlers):
            handler.close()
    diagnostics._logger = diagnostics._logger_key = diagnostics._log_path = None
    diagnostics._last_stages.clear()


def log_text():
    return Path(diagnostics.get_log_path()).read_text(encoding="utf-8")


def test_error_logs_allow_only_diagnostic_fields():
    diagnostics.log_event({"type": "result", "file": "points.laz", "status": "error", "phase": "write",
                           "error_type": "FileNotFoundError", "error_path": "missing/result.laz",
                           "message": "result path missing", "traceback": "Traceback: failing file write",
                           "record_audit": {"metadata_audit": {"payload_base64": "PRIVATE_METADATA_BYTES"}},
                           "info": {"approval": "PRIVATE_APPROVAL"}, "points": [[123456.12345, 2, 3]],
                           "config": {"custom": "PRIVATE_CONFIG"}})
    diagnostics.log_event({"type": "result", "status": "success", "message": "PRIVATE_SUCCESS_MESSAGE"})
    text = log_text()
    assert "FileNotFoundError" in text and "missing/result.laz" in text
    assert "Traceback: failing file write" in text
    assert all(secret not in text for secret in ["PRIVATE_", "payload_base64", "record_audit", "123456.12345"])


def test_stage_updates_are_throttled_but_phase_change_is_recorded():
    for _ in range(100):
        diagnostics.log_event({"type": "stage", "file": "input.las", "phase": "read",
                               "message": "PRIVATE_STAGE_PAYLOAD"})
    diagnostics.log_event({"type": "stage", "file": "input.las", "phase": "write"})
    text = log_text()
    assert len(text.splitlines()) == 2
    assert '"phase": "read"' in text and '"phase": "write"' in text
    assert "PRIVATE_STAGE_PAYLOAD" not in text


def test_unwritable_log_location_never_raises(tmp_path, monkeypatch, capsys):
    blocked = tmp_path / "regular-file"
    blocked.write_text("not a directory")
    monkeypatch.setenv("PCR_LOG_DIR", str(blocked / "logs"))
    diagnostics.log_event({"type": "result", "status": "error", "message": "still report the original error"})
    try:
        raise FileNotFoundError("original failure")
    except FileNotFoundError:
        diagnostics.log_exception("write")
    assert diagnostics.get_log_path() is None
    assert capsys.readouterr().err == ""


def test_disk_write_failure_never_interrupts_logging_client(monkeypatch, capsys):
    assert diagnostics.get_log_path()
    handler = diagnostics._logger.handlers[0]

    def disk_full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(handler.stream, "write", disk_full)
    diagnostics.log_event({"type": "error", "message": "original work failure"})
    assert diagnostics.get_log_path() is None
    assert capsys.readouterr().err == ""


def test_log_rotation_keeps_bounded_files(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "MAX_LOG_BYTES", 600)
    monkeypatch.setattr(diagnostics, "BACKUP_COUNT", 2)
    for i in range(30):
        diagnostics.log_event({"type": "error", "phase": f"failure_{i}", "message": "x" * 300})
    files = list((tmp_path / "logs").glob("*.log*"))
    assert len(files) == 3
    assert all(path.stat().st_size <= 600 for path in files)
    assert "failure_29" in log_text()
    assert "failure_0\"" not in "".join(path.read_text() for path in files)


def test_exception_hook_logs_traceback_and_preserves_previous_hook(monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "excepthook", lambda *args: calls.append(args))
    diagnostics.install_exception_hook()
    first_hook = sys.excepthook
    diagnostics.install_exception_hook()
    assert sys.excepthook is first_hook
    try:
        raise FileNotFoundError(2, "missing file", "jobs.json")
    except FileNotFoundError:
        info = sys.exc_info()
        sys.excepthook(*info)
    text = log_text()
    assert calls == [info]
    assert "gui_unhandled" in text and "FileNotFoundError" in text and "jobs.json" in text
    assert "Traceback" in text


def worker(*args, env=None):
    process = subprocess.run([sys.executable, "-m", "pcreducer.worker", *map(str, args)],
                             cwd=ROOT, env=env, text=True, capture_output=True, timeout=30)
    events = [json.loads(line) for line in process.stdout.splitlines()]
    return process, next(event for event in reversed(events) if event.get("type") == "result")


def test_missing_config_reports_original_path_and_persistent_traceback(tmp_path):
    missing = tmp_path / "missing-jobs.json"
    process, result = worker("--config", missing)
    assert process.returncode == 1
    assert result["status"] == "error" and result["error_type"] == "FileNotFoundError"
    assert result["error_path"] == str(missing)
    log = Path(result["log_file"])
    assert log.parent == tmp_path / "logs"
    assert "FileNotFoundError" in log.read_text(encoding="utf-8")
    assert "Traceback" in log.read_text(encoding="utf-8")


def test_batch_csv_records_error_location_and_log_path_without_traceback(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    missing = tmp_path / "missing-source.xyz"
    request = tmp_path / "jobs.json"
    request.write_text(json.dumps({"jobs": [asdict(JobConfig(input_path=str(missing), output_dir=str(output)))]}))
    process, result = worker("--config", request)
    assert process.returncode == 0 and result["status"] == "error"
    reports = list(output.glob("batch_report*.csv"))
    assert len(reports) == 1
    with reports[0].open(encoding="utf-8-sig", newline="") as source:
        row = next(csv.DictReader(source))
    assert row["error_type"] == "FileNotFoundError"
    assert row["phase"] == "setup" and row["error_path"] == str(missing)
    assert row["log_file"] == result["log_file"]
    assert Path(row["log_file"]).is_file()
    assert "traceback" not in row


def test_worker_still_returns_original_error_when_logs_cannot_open(tmp_path):
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory")
    env = dict(os.environ, PCR_LOG_DIR=str(blocked / "logs"))
    process, result = worker("--config", tmp_path / "missing.json", env=env)
    assert process.returncode == 1
    assert result["error_type"] == "FileNotFoundError"
    assert "log_file" not in result
    assert not process.stderr
