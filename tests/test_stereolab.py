"""Regression tests for safely archiving arbitrary LAS/LAZ metadata.

All fixtures are synthetic and contain 100 points. They do not access or
rewrite any user point cloud.
"""
import base64
import hashlib
import json
from pathlib import Path

import laspy
from laspy.vlrs.vlrlist import VLRList
import numpy as np
import pytest
from pyproj import CRS

from pcreducer.contracts import CloudError, JobConfig
from pcreducer.engine import run_job
from pcreducer.formats import inspect_cloud, verify_output, write_subset


SCHEMA = "stereolab.m10_integrated_cloud/1"
CLASSES = {"conditional": 2, "rejected": 5, "untested": 4, "verified": 3}
SELECTED = np.array([0, 2, 4, 10, 40, 41, 45, 70, 72, 74], dtype=np.uint64)


def metadata():
    return {
        "schema": SCHEMA,
        "quality_classes": dict(CLASSES),
        "quality_counts": {"conditional": 40, "rejected": 10, "untested": 20, "verified": 30},
        "fields": ["quality_class", "grade"],
        "approval": {"approved": False, "review_required": True, "reviewer": None},
        "height": {"mode": "original", "offset_m": 0.0, "reference": "ellipsoid"},
        "eligibility": {"gcp": False, "analysis": True, "reason": "사용 전 검토 필요"},
        "source": {"name": "synthetic regression fixture", "versions": [1, "m10"], "threshold": 0.125},
    }


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def make_cloud(path, *, location="vlr", payload=None, quality_type=np.uint8, include_quality=True,
               quality_scale=None, codes=None):
    h = laspy.LasHeader(version="1.4", point_format=7)
    h.scales = [.0001, .0001, .0001]
    h.offsets = [500000., 4100000., 100.]
    h.add_crs(CRS.from_epsg(32652))
    if include_quality:
        params = {"name": "quality_class", "type": quality_type, "description": "StereoLab quality code"}
        if quality_scale is not None:
            params.update(scales=[quality_scale], offsets=[0.])
        h.add_extra_dim(laspy.ExtraBytesParams(**params))
    h.add_extra_dim(laspy.ExtraBytesParams(name="grade", type=np.uint16, description="Unmodified grade"))
    cloud = laspy.LasData(h)
    ids = np.arange(100)
    cloud.x = 500000 + ids * .01
    cloud.y = 4100000 + ids * .02
    cloud.z = 100 + ids * .005
    cloud.intensity = ids * 19
    cloud.classification = ids % 7
    cloud.return_number = ids % 3 + 1
    cloud.number_of_returns = np.full(100, 3)
    cloud.red = ids * 31
    cloud.green = ids * 51
    cloud.blue = ids * 101
    cloud.gps_time = ids * .25 + 123456.5
    cloud.grade = ids * 13 + 7
    if include_quality:
        values = np.repeat([2, 3, 4, 5], [40, 30, 20, 10]) if codes is None else codes
        cloud.quality_class = values
    record = laspy.VLR(user_id="StereoLab", record_id=11, description="M10 integrated cloud",
                       record_data=encoded(metadata()) if payload is None else payload)
    if location == "vlr":
        cloud.header.vlrs.append(record)
    else:
        cloud.evlrs = VLRList([record])
    cloud.write(path)
    return cloud


def records(cloud, location):
    values = cloud.header.vlrs if location == "vlr" else cloud.evlrs
    return [r for r in (values or []) if r.user_id == "StereoLab" and r.record_id == 11]


def assert_archive(audit, payload, *, location="vlr", user_id="StereoLab", record_id=11,
                   description="M10 integrated cloud"):
    entries = audit["metadata_audit"]["archived_metadata"]
    matching = [entry for entry in entries if entry["location"] == location
                and entry["user_id"] == user_id and entry["record_id"] == record_id]
    assert len(matching) == 1
    entry = matching[0]
    assert base64.b64decode(entry["payload_base64"], validate=True) == payload
    assert entry["payload_sha256"] == hashlib.sha256(payload).hexdigest()
    assert entry["description"] == description
    assert entry["reason"]
    assert audit["metadata_audit"]["metadata_warnings"]
    return entry


def assert_subset_preserved(src, dst, audit, payload, *, location="vlr"):
    original = laspy.read(src)
    output = laspy.read(dst)
    assert_archive(audit, payload, location=location)
    assert not records(output, "vlr")
    assert not records(output, "evlr")
    assert output.points.array.tobytes() == original.points.array[SELECTED].tobytes()
    np.testing.assert_array_equal(output.header.scales, original.header.scales)
    np.testing.assert_array_equal(output.header.offsets, original.header.offsets)
    assert output.header.parse_crs().equals(original.header.parse_crs())
    assert output.header.point_count == len(SELECTED)
    assert audit["count"] == len(SELECTED)
    check = verify_output(src, dst, SELECTED)
    assert check["point_records_match"] and check["metadata_match"]
    return output


@pytest.mark.parametrize("source_ext,destination_ext", [("las", "las"), ("laz", "laz"), ("las", "laz"), ("laz", "las")])
@pytest.mark.parametrize("location", ["vlr", "evlr"])
def test_stereolab_original_json_is_archived_and_point_attributes_are_preserved(tmp_path, source_ext, destination_ext, location):
    src = tmp_path / f"StereoLab 원본.{source_ext}"
    dst = tmp_path / f"StereoLab 선택.{destination_ext}"
    # Deliberate whitespace and UTF-8 distinguish byte preservation from a
    # JSON parse/re-serialization that only preserves equivalent values.
    payload = json.dumps(metadata(), ensure_ascii=False, indent=2).encode("utf-8") + b" \n"
    make_cloud(src, location=location, payload=payload)
    source_bytes = src.read_bytes()
    info = inspect_cloud(src)
    assert info.count == 100
    assert info.notes

    audit = write_subset(src, dst, SELECTED)
    output = assert_subset_preserved(src, dst, audit, payload, location=location)
    archived = json.loads(base64.b64decode(assert_archive(audit, payload, location=location)["payload_base64"]))
    assert archived == metadata()
    # Source approval and counts remain source provenance, not active output
    # metadata that could mistakenly describe the reduced point cloud.
    assert archived["approval"]["approved"] is False
    assert archived["eligibility"]["gcp"] is False
    assert sum(archived["quality_counts"].values()) == 100
    assert len(output.points) == 10
    np.testing.assert_array_equal(output.quality_class, laspy.read(src).quality_class[SELECTED])
    np.testing.assert_array_equal(output.grade, laspy.read(src).grade[SELECTED])
    assert src.read_bytes() == source_bytes


@pytest.mark.parametrize("location", ["vlr", "evlr"])
@pytest.mark.parametrize("payload", [
    b'{"schema":',
    encoded({**metadata(), "schema": "stereolab.m10_integrated_cloud/2"}),
    encoded({**metadata(), "schema": "some.other.schema/1"}),
    b'[]',
    b'null',
    b'\xff invalid UTF8\x00',
    encoded(metadata())[:-1] + b',"schema":"stereolab.m10_integrated_cloud/1"}',
    encoded(metadata())[:-1] + b',"unrelated_number":NaN}',
    encoded(metadata())[:-1] + b',"unrelated_number":Infinity}',
    encoded({**metadata(), "quality_counts": {"verified": -1, "unexpected": True}}),
], ids=["malformed_json", "unknown_version", "unknown_schema", "array_root", "null_root", "invalid_utf8", "duplicate_key", "nan", "infinity", "contradictory_counts"])
def test_arbitrary_stereolab_payload_never_blocks_subset_or_changes_archive(tmp_path, location, payload):
    src, dst = tmp_path / "arbitrary.laz", tmp_path / "subset.laz"
    make_cloud(src, location=location, payload=payload)
    assert inspect_cloud(src).count == 100
    audit = write_subset(src, dst, SELECTED)
    assert_subset_preserved(src, dst, audit, payload, location=location)


@pytest.mark.parametrize("params", [
    {"include_quality": False},
    {"quality_type": np.float32},
    {"quality_scale": .5},
    {"codes": np.full(100, 99, dtype=np.uint8)},
], ids=["missing_quality_class", "float_quality_class", "scaled_quality_class", "unmapped_quality_codes"])
def test_custom_metadata_does_not_impose_quality_class_schema(tmp_path, params):
    src, dst = tmp_path / "uninterpreted.las", tmp_path / "subset.las"
    payload = encoded(metadata())
    make_cloud(src, **params)
    assert inspect_cloud(src).count == 100
    audit = write_subset(src, dst, SELECTED)
    assert_subset_preserved(src, dst, audit, payload)


@pytest.mark.parametrize("user_id,record_id", [("OtherVendor", 11), ("StereoLab", 12)])
def test_unknown_vendor_and_record_id_are_archived(tmp_path, user_id, record_id):
    src, dst = tmp_path / "vendor.las", tmp_path / "subset.las"
    cloud = make_cloud(src)
    record = records(cloud, "vlr")[0]
    cloud.header.vlrs.remove(record)
    cloud.header.vlrs.append(laspy.VLR(user_id=user_id, record_id=record_id,
                                   description=record.description, record_data=record.record_data_bytes()))
    cloud.write(src)
    assert inspect_cloud(src).count == 100
    audit = write_subset(src, dst, SELECTED)
    assert_archive(audit, encoded(metadata()), user_id=user_id, record_id=record_id)
    output = laspy.read(dst)
    assert not any(v.user_id == user_id and v.record_id == record_id for v in output.header.vlrs)
    assert output.points.array.tobytes() == laspy.read(src).points.array[SELECTED].tobytes()
    assert verify_output(src, dst, SELECTED)["metadata_match"]


def test_archiving_metadata_does_not_disable_point_attribute_verification(tmp_path):
    src, dst = tmp_path / "source.las", tmp_path / "subset.las"
    make_cloud(src)
    write_subset(src, dst, SELECTED)
    cloud = laspy.read(dst)
    cloud.grade[0] += 1
    cloud.write(dst)
    with pytest.raises(CloudError):
        verify_output(src, dst, SELECTED)


def test_unknown_metadata_original_bytes_reach_final_engine_report(tmp_path):
    src = tmp_path / "vendor_source.laz"
    cloud = make_cloud(src)
    # Use arbitrary non-JSON bytes: report archival must not assume a decoder.
    payload = b"vendor header\x00\xff\x01" + bytes(range(256))
    record = records(cloud, "vlr")[0]
    cloud.header.vlrs.remove(record)
    cloud.header.vlrs.append(laspy.VLR(user_id="UnknownVendor", record_id=51000,
                                   description="opaque metadata", record_data=payload))
    cloud.write(src)
    original = src.read_bytes()
    result = run_job(JobConfig(input_path=str(src), output_dir=str(tmp_path / "output"),
                              mode="distance", radius=.1, confirm_cartesian=True,
                              confirm_z_unit=True, chunk_points=17))
    assert result["status"] == "success", result
    report_path = Path(result["report"])
    assert report_path.name.endswith(".report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert_archive(report["record_audit"], payload, user_id="UnknownVendor", record_id=51000,
                   description="opaque metadata")
    output = laspy.read(result["output"])
    ids = np.asarray(output.intensity, dtype=np.uint64) // 19
    assert 1 < len(ids) < 100
    assert output.points.array.tobytes() == laspy.read(src).points.array[ids].tobytes()
    assert not any(v.user_id == "UnknownVendor" for v in output.header.vlrs)
    assert src.read_bytes() == original
