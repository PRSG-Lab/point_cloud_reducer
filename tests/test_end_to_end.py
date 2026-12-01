"""Behavioral end-to-end checks of spatial reduction and safe publication."""
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pcreducer.contracts import JobConfig

ROOT = Path(__file__).resolve().parents[1]


def worker(*args):
    run = subprocess.run([sys.executable, "-m", "pcreducer.worker", *map(str, args)], cwd=ROOT, text=True, capture_output=True, timeout=120)
    events = []
    for line in run.stdout.splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    results = [event for event in events if event.get("type") == "result"]
    assert results, f"No result event: {run.returncode}\n{run.stdout}\n{run.stderr}"
    return results[-1], events


def run_config(tmp_path, config):
    request = tmp_path / "job.json"
    request.write_text(json.dumps({"jobs": [asdict(config)]}), encoding="utf-8")
    return worker("--config", request)[0]


@pytest.fixture
def source(tmp_path):
    xyz = np.array([(x / 2, y / 2, (x % 3) / 20) for x in range(21) for y in range(17)], dtype=float)
    rows = [f"{x:.6f} {y:.6f} {z:.6f} {i} tag_{i}" for i, (x, y, z) in enumerate(xyz)]
    src = tmp_path / "한글 점군.xyz"
    src.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return src, xyz, rows


def config_for(tmp_path, source_path, **kwargs):
    return JobConfig(input_path=str(source_path), output_dir=str(tmp_path / "output"), mode="distance", radius=1.01,
                     confirm_cartesian=True, confirm_z_unit=True, **kwargs)


def test_distance_mode_preserves_records_and_covers_input(tmp_path, source):
    src, xyz, original_rows = source
    before = src.read_bytes()
    result = run_config(tmp_path, config_for(tmp_path, src))
    assert result["status"] == "success", result
    output = Path(result["output"])
    retained_rows = [r for r in output.read_text(encoding="utf-8-sig").splitlines() if r.strip() and not r.startswith("#")]
    assert 1 < len(retained_rows) < len(original_rows)
    assert all(row in original_rows for row in retained_rows)
    indices = [original_rows.index(row) for row in retained_rows]
    assert indices == sorted(indices)
    retained = xyz[indices]
    tree = cKDTree(retained)
    assert tree.query(retained, k=2)[0][:, 1].min() >= 1.01 - 1e-9
    assert tree.query(xyz)[0].max() <= 1.01 + 1e-9
    assert src.read_bytes() == before
    assert Path(result["report"]).is_file()


def test_chunk_size_does_not_change_selection(tmp_path, source):
    src, _, _ = source
    a = run_config(tmp_path, config_for(tmp_path, src, chunk_points=19))
    b = run_config(tmp_path, config_for(tmp_path, src, chunk_points=103))
    assert a["status"] == b["status"] == "success", (a, b)
    assert a["output"] != b["output"]
    assert Path(a["output"]).read_bytes() == Path(b["output"]).read_bytes()


def test_n_one_retains_all_records(tmp_path, source):
    src, _, rows = source
    config = config_for(tmp_path, src)
    config.mode = "ratio"
    config.n = 1
    result = run_config(tmp_path, config)
    assert result["status"] == "success", result
    assert Path(result["output"]).read_text(encoding="utf-8-sig").splitlines() == rows


def test_target_miss_requires_explicit_finalize(tmp_path):
    src = tmp_path / "duplicates.xyz"
    src.write_text("".join(f"0 0 0 {i}\n" for i in range(40)), encoding="utf-8")
    config = config_for(tmp_path, src)
    config.mode = "ratio"
    config.n = 2
    result = run_config(tmp_path, config)
    assert result["status"] == "target_missed", result
    assert result["kept"] == 1
    pending = Path(result["pending_report"])
    assert pending.is_file()
    if result.get("output"):
        assert not Path(result["output"]).is_file()
    saved, _ = worker("--finalize", pending)
    assert saved["status"] == "success", saved
    assert Path(saved["output"]).is_file()


def test_preexisting_cancel_does_not_publish(tmp_path, source):
    src, _, _ = source
    flag = tmp_path / "cancel.flag"
    flag.touch()
    cfg = config_for(tmp_path, src, cancel_file=str(flag))
    result = run_config(tmp_path, cfg)
    assert result["status"] == "cancelled", result
    assert not list((tmp_path / "output").glob("*.xyz"))


@pytest.mark.parametrize("radius", [0, -1, float("nan"), float("inf")])
def test_invalid_distance_is_rejected(tmp_path, source, radius):
    src, _, _ = source
    cfg = config_for(tmp_path, src)
    cfg.radius = radius
    result = run_config(tmp_path, cfg)
    assert result["status"] == "error", result
    assert not list((tmp_path / "output").glob("*.xyz"))


def test_unknown_coordinate_units_require_confirmation(tmp_path, source):
    src, _, _ = source
    cfg = config_for(tmp_path, src)
    cfg.confirm_cartesian = False
    cfg.confirm_z_unit = False
    result = run_config(tmp_path, cfg)
    assert result["status"] == "error", result


@pytest.mark.parametrize("extension", [".las", ".laz"])
def test_las_laz_end_to_end_preserves_all_point_bytes(tmp_path, extension):
    import laspy
    xyz = np.array([(x / 2, y / 2, (x % 3) / 20) for x in range(15) for y in range(13)])
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.scales = [0.01, 0.01, 0.01]
    header.offsets = [500000, 4000000, 0]
    cloud = laspy.LasData(header)
    cloud.x = xyz[:, 0] + 500000
    cloud.y = xyz[:, 1] + 4000000
    cloud.z = xyz[:, 2]
    cloud.intensity = np.arange(len(xyz), dtype=np.uint16)
    cloud.classification = np.arange(len(xyz), dtype=np.uint8) % 10
    cloud.return_number = np.ones(len(xyz), dtype=np.uint8)
    cloud.number_of_returns = np.full(len(xyz), 2, dtype=np.uint8)
    cloud.red = np.arange(len(xyz), dtype=np.uint16) * 17
    cloud.gps_time = np.arange(len(xyz)) + 0.25
    src = tmp_path / ("원본 속성" + extension)
    cloud.write(src)
    original = src.read_bytes()
    result = run_config(tmp_path, config_for(tmp_path, src))
    assert result["status"] == "success", result
    after = laspy.read(result["output"])
    original_cloud = laspy.read(src)
    ids = np.asarray(after.intensity, dtype=np.int64)
    assert 1 < len(ids) < len(xyz)
    assert after.points.array.tobytes() == original_cloud.points.array[ids].tobytes()
    assert np.array_equal(after.header.scales, original_cloud.header.scales)
    assert np.array_equal(after.header.offsets, original_cloud.header.offsets)
    assert src.read_bytes() == original


@pytest.mark.parametrize("binary", [False, True])
def test_ply_end_to_end_keeps_scalar_attributes(tmp_path, binary):
    import struct
    src = tmp_path / "attributes.ply"
    xyz = np.array([(x / 2, y / 2, (x % 3) / 20) for x in range(15) for y in range(13)])
    encoding = "binary_little_endian" if binary else "ascii"
    header = f"ply\nformat {encoding} 1.0\nelement vertex {len(xyz)}\nproperty double x\nproperty double y\nproperty double z\nproperty uint source_id\nproperty uchar red\nend_header\n".encode()
    records = [struct.pack("<dddIB", *point, i, i % 256) if binary else f"{point[0]} {point[1]} {point[2]} {i} {i % 256}\n".encode() for i, point in enumerate(xyz)]
    src.write_bytes(header + b"".join(records))
    before = src.read_bytes()
    result = run_config(tmp_path, config_for(tmp_path, src))
    assert result["status"] == "success", result
    raw = Path(result["output"]).read_bytes()
    output_header, body = raw.split(b"end_header\n", 1)
    assert b"property uint source_id" in output_header
    if binary:
        kept = [body[i:i+29] for i in range(0, len(body), 29)]
    else:
        kept = body.splitlines(keepends=True)
    assert 1 < len(kept) < len(records)
    assert all(record in records for record in kept)
    assert src.read_bytes() == before


@pytest.mark.parametrize("extension", [".las", ".laz"])
def test_las14_crs_extra_bytes_work_through_engine(tmp_path, extension):
    import laspy
    from pyproj import CRS
    src = tmp_path / ("crs_extra" + extension)
    header = laspy.LasHeader(point_format=7, version="1.4")
    header.scales = [.001, .001, .001]
    header.offsets = [500000, 4100000, 100]
    header.add_crs(CRS.from_epsg(32652))
    header.add_extra_dim(laspy.ExtraBytesParams(name="source_id", type=np.uint32))
    cloud = laspy.LasData(header)
    xy = np.asarray([(x * .2, y * .2) for x in range(25) for y in range(23)])
    cloud.x = xy[:, 0] + 500000
    cloud.y = xy[:, 1] + 4100000
    cloud.z = np.full(len(xy), 100.)
    cloud.source_id = np.arange(len(xy), dtype=np.uint32)
    cloud.write(src)
    result = run_config(tmp_path, config_for(tmp_path, src))
    assert result["status"] == "success", result
    output = laspy.read(result["output"])
    original = laspy.read(src)
    ids = np.asarray(output.source_id, dtype=np.int64)
    assert output.header.parse_crs().equals(original.header.parse_crs())
    assert output.points.array.tobytes() == original.points.array[ids].tobytes()
    assert output.header.point_count == len(ids)
