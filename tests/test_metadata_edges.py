import base64
import json

import laspy
import numpy as np
import pytest

from pcreducer.formats import inspect_cloud, verify_output, write_subset


@pytest.mark.parametrize('extension', ['las', 'laz'])
def test_malformed_wkt_is_archived_and_encoding_bit_cleared(tmp_path, extension):
    src, dest = tmp_path / 'source.las', tmp_path / f'output.{extension}'
    header = laspy.LasHeader(version='1.4', point_format=7)
    payload = b'This is not a coordinate reference system.\x00'
    header.vlrs.append(laspy.VLR(user_id='LASF_Projection', record_id=2112,
                                description='broken WKT', record_data=payload))
    header.global_encoding.value |= 16
    cloud = laspy.LasData(header)
    cloud.x, cloud.y, cloud.z = [1, 2, 3], [4, 5, 6], [7, 8, 9]
    cloud.write(src)
    info = inspect_cloud(src)
    assert info.crs_wkt is None
    assert any('좌표계' in note for note in info.notes)
    ids = np.array([0, 2], dtype=np.uint64)
    audit = write_subset(src, dest, ids)
    entry, = audit['metadata_audit']['archived_metadata']
    assert base64.b64decode(entry['payload_base64']) == payload
    assert entry['user_id'] == 'LASF_Projection'
    with laspy.open(dest) as reader:
        assert not reader.header.global_encoding.wkt
        assert not any(v.user_id == 'LASF_Projection' for v in reader.header.vlrs)
    assert verify_output(src, dest, ids)['point_records_match']


def test_extra_header_regions_are_archived_exactly(tmp_path):
    src, dest = tmp_path / 'source.las', tmp_path / 'output.laz'
    header = laspy.LasHeader(version='1.4', point_format=7)
    header.extra_header_bytes = b'opaque-header\xff\x00'
    header.extra_vlr_bytes = b'opaque-padding\xfe\x00'
    cloud = laspy.LasData(header)
    cloud.x, cloud.y, cloud.z = [1, 2], [3, 4], [5, 6]
    cloud.write(src)
    ids = np.array([1], dtype=np.uint64)
    audit = write_subset(src, dest, ids)
    archived = {a['location']: base64.b64decode(a['payload_base64'])
                for a in audit['metadata_audit']['archived_metadata']}
    assert archived == {'extra_header_bytes': header.extra_header_bytes,
                        'extra_vlr_bytes': header.extra_vlr_bytes}
    with laspy.open(dest) as reader:
        assert reader.header.extra_header_bytes == b''
        assert reader.header.extra_vlr_bytes == b''
    assert verify_output(src, dest, ids)['point_records_match']


def test_non_ascii_vendor_description_can_be_written_to_json_report(tmp_path):
    src, dest = tmp_path / 'source.las', tmp_path / 'output.las'
    header = laspy.LasHeader(version='1.4', point_format=7)
    header.vlrs.append(laspy.VLR(user_id='vendor', record_id=17,
                                description='description', record_data=b'payload'))
    cloud = laspy.LasData(header)
    cloud.x, cloud.y, cloud.z = [1, 2], [3, 4], [5, 6]
    cloud.write(src)
    with src.open('r+b') as stream:
        stream.seek(375 + 22)
        stream.write(b'\xff\xfe\x00')
    info = inspect_cloud(src)
    json.dumps(info.metadata, ensure_ascii=False)
    ids = np.array([0], dtype=np.uint64)
    audit = write_subset(src, dest, ids)
    json.dumps(audit, ensure_ascii=False)
    entry, = audit['metadata_audit']['archived_metadata']
    assert base64.b64decode(entry['payload_base64']) == b'payload'
    assert base64.b64decode(entry['record_header_base64'])[22:25] == b'\xff\xfe\x00'
    assert verify_output(src, dest, ids)['point_records_match']
