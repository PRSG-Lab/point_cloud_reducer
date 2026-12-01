from pathlib import Path
import base64
import hashlib
import numpy as np
import pytest
import laspy
from laspy.vlrs.vlrlist import VLRList
from pyproj import CRS

from pcreducer.contracts import TextOptions, CloudError, Cancelled
from pcreducer.formats import inspect_cloud, iter_xyz, write_subset, verify_output


def xyz_all(path, options=None):
    pieces = list(iter_xyz(path, options, chunk_points=2))
    return np.concatenate(pieces) if pieces else np.empty((0,3))


def make_ply(path, encoding='ascii'):
    endian = '>' if encoding.endswith('big_endian') else '<'
    dtype = np.dtype([('x', endian+'f8'), ('y', endian+'f4'), ('z', endian+'f8'),
                      ('red', 'u1'), ('nx', endian+'f4'), ('confidence', endian+'u2')])
    data = np.zeros(5, dtype=dtype)
    data['x'] = [1.123456789123,2,3,4,5]
    data['y'] = [11,12,13,14,15]
    data['z'] = [21,22,23,24,25]
    data['red'] = [0,20,80,160,255]
    data['nx'] = [0.1,0.2,0.3,0.4,0.5]
    data['confidence'] = [1,100,200,300,65535]
    header = ('ply\nformat '+encoding+' 1.0\ncomment source CRS unknown\n'
              'element vertex 5\nproperty double x\nproperty float y\nproperty double z\n'
              'property uchar red\nproperty float nx\nproperty ushort confidence\n'
              'element face 0\nproperty list uchar int vertex_indices\nend_header\n').encode()
    if encoding == 'ascii':
        payload = b''.join((' '.join(str(row[n]) for n in dtype.names)+'\n').encode() for row in data)
    else:
        payload = data.tobytes()
    path.write_bytes(header+payload)
    return data


def make_las(path, version='1.4', fmt=7):
    h = laspy.LasHeader(version=version, point_format=fmt)
    h.scales = [0.001,0.001,0.0001]
    h.offsets = [400000,4000000,-100]
    h.add_crs(CRS.from_epsg(32652))
    h.add_extra_dim(laspy.ExtraBytesParams(name='confidence', type=np.float64))
    cloud = laspy.LasData(h)
    cloud.x = np.arange(20)*.125 + 400000.123
    cloud.y = np.arange(20)*.25 + 4000000.321
    cloud.z = np.arange(20)*.1 - 88.2345
    cloud.intensity = np.arange(20,dtype=np.uint16)*11
    cloud.classification = np.arange(20)%5
    cloud.return_number = np.arange(20)%3+1
    cloud.number_of_returns = np.full(20,3)
    cloud.confidence = np.linspace(.0123456789,.999999,20)
    if fmt in {1,3,6,7,8}:
        cloud.gps_time = np.linspace(1e9,1e9+10,20)
    if fmt in {2,3,7,8}:
        cloud.red = np.arange(20)*1000
        cloud.green = np.arange(20)*2000
        cloud.blue = np.arange(20)*3000
    if fmt == 8:
        cloud.nir = np.arange(20)*400
    if version == '1.4':
        cloud.evlrs = VLRList([laspy.VLR(user_id='LASF_Spec', record_id=3, description='text', record_data=b'preserve text')])
    cloud.write(path)
    return cloud


@pytest.mark.parametrize('encoding', ['ascii','binary_little_endian','binary_big_endian'])
def test_ply_preserves_every_scalar_record(tmp_path, encoding):
    src, dst = tmp_path/'입력.ply', tmp_path/'선택 결과.ply'
    data = make_ply(src,encoding)
    info = inspect_cloud(src)
    assert info.count == 5
    ids = np.array([0,2,4], dtype=np.uint64)
    expected = xyz_all(src)[ids]
    result = write_subset(src,dst,ids)
    assert result['count']==3
    assert verify_output(src,dst,ids)['metadata_match']
    np.testing.assert_array_equal(xyz_all(dst), expected)
    # Check raw payload independently of the adapter's own parser/verifier.
    src_payload = src.read_bytes().split(b'end_header\n',1)[1]
    dst_payload = dst.read_bytes().split(b'end_header\n',1)[1]
    if encoding == 'ascii':
        rows = src_payload.splitlines(keepends=True)
        assert dst_payload == b''.join(rows[int(i)] for i in ids)
    else:
        assert dst_payload == b''.join(src_payload[int(i)*data.dtype.itemsize:(int(i)+1)*data.dtype.itemsize] for i in ids)
    with pytest.raises(CloudError):
        write_subset(src,dst,ids)


@pytest.mark.parametrize('version,fmt', [('1.2',0),('1.2',3),('1.3',2),('1.4',6),('1.4',7),('1.4',8)])
@pytest.mark.parametrize('ext',['las','laz'])
def test_las_laz_exact_records_and_metadata(tmp_path,version,fmt,ext):
    src, dst = tmp_path/f'입력.{ext}', tmp_path/f'결과.{"laz" if ext=="las" else "las"}'
    cloud = make_las(src,version,fmt)
    info = inspect_cloud(src)
    assert info.count==20
    assert info.horizontal_unit=='m'
    assert info.vertical_unit is None
    ids = np.array([0,3,6,11,19],dtype=np.uint64)
    write_subset(src,dst,ids)
    assert verify_output(src,dst,ids)['point_records_match']
    result = laspy.read(dst)
    assert result.points.array.tobytes()==cloud.points.array[ids].tobytes()
    np.testing.assert_array_equal(result.header.scales,cloud.header.scales)


def test_xyz_csv_header_columns_and_raw_tokens(tmp_path):
    src, dst = tmp_path/'input.csv',tmp_path/'out.csv'
    src.write_bytes(('\ufeffname,easting,northing,height,color\r\n'
                     '# comment\r\n'
                     '"a,b",100.00000000000001,2,3,red\r\n'
                     'other,200,4,6,green\r\n'
                     '\r\n'
                     'last,300,8,9,blue').encode('utf8'))
    o = TextOptions(header_lines=1,x_col=1,y_col=2,z_col=3)
    assert inspect_cloud(src,o).count==3
    ids=np.array([0,2],dtype=np.int64)
    write_subset(src,dst,ids,o)
    assert verify_output(src,dst,ids,o)['point_records_match']
    assert b'100.00000000000001' in dst.read_bytes()
    assert b'other' not in dst.read_bytes()


@pytest.mark.parametrize('text',['1 2 3\n4 5 nan\n','1 2 3\n4 5\n','1 2 3\n4 inf 6\n'])
def test_bad_text_never_skipped(tmp_path,text):
    src=tmp_path/'bad.xyz';src.write_text(text)
    with pytest.raises(CloudError): inspect_cloud(src)
    with pytest.raises(CloudError): list(iter_xyz(src))


@pytest.mark.parametrize('uid,rid', [('vendor',1),('copc',1)])
def test_custom_metadata_and_copc_records_are_archived(tmp_path,uid,rid):
    # This exercises metadata handling, not a complete COPC hierarchy fixture.
    src,dst=tmp_path/'custom.las',tmp_path/'subset.laz'
    payload=b'\0'*160
    h=laspy.LasHeader(version='1.4',point_format=6)
    h.vlrs.append(laspy.VLR(user_id=uid,record_id=rid,record_data=payload))
    cloud=laspy.LasData(h)
    cloud.x=[1,2,3];cloud.y=[4,5,6];cloud.z=[7,8,9]
    cloud.intensity=[10,20,30]
    cloud.write(src)
    assert inspect_cloud(src).count==3
    ids=np.array([0,2],dtype=np.uint64)
    audit=write_subset(src,dst,ids)
    output=laspy.read(dst)
    assert output.points.array.tobytes()==laspy.read(src).points.array[ids].tobytes()
    assert not any(v.user_id==uid and v.record_id==rid for v in output.header.vlrs)
    entries=audit['metadata_audit']['archived_metadata']
    entry=next(e for e in entries if e['user_id']==uid and e['record_id']==rid)
    assert entry['location']=='vlr'
    assert base64.b64decode(entry['payload_base64'],validate=True)==payload
    assert entry['payload_sha256']==hashlib.sha256(payload).hexdigest()
    assert verify_output(src,dst,ids)['point_records_match']


@pytest.mark.parametrize('point_format',[4,5,9,10])
def test_waveform_point_layout_remains_a_structural_limitation(tmp_path,point_format):
    src=tmp_path/'waveform.las'
    header=laspy.LasHeader(version='1.4',point_format=point_format)
    cloud=laspy.LasData(header)
    cloud.x=[1];cloud.y=[2];cloud.z=[3]
    cloud.write(src)
    with pytest.raises(CloudError):
        inspect_cloud(src)


def test_ply_corrupt_and_mesh_rejected(tmp_path):
    src=tmp_path/'bad.ply'
    make_ply(src,'binary_big_endian');src.write_bytes(src.read_bytes()[:-1])
    with pytest.raises(CloudError): inspect_cloud(src)
    make_ply(src);src.write_bytes(src.read_bytes().replace(b'element face 0',b'element face 1'))
    with pytest.raises(CloudError): inspect_cloud(src)
    make_ply(src);src.write_bytes(src.read_bytes()+b'0 0 0 0 0 0\n')
    with pytest.raises(CloudError): inspect_cloud(src)


def test_selection_validation_and_cancel_cleanup(tmp_path):
    src=tmp_path/'points.xyz';src.write_text('1 2 3\n4 5 6\n')
    dst=tmp_path/'out.xyz'
    for ids in [np.array([1,0]),np.array([0,0]),np.array([-1]),np.array([2])]:
        with pytest.raises(CloudError): write_subset(src,dst,ids)
        assert not dst.exists()
    def cancel(): raise Cancelled()
    with pytest.raises(Cancelled): write_subset(src,dst,np.array([0]),cancel=cancel)
    assert not dst.exists()


def test_tampering_detected(tmp_path):
    src,dst=tmp_path/'s.xyz',tmp_path/'d.xyz'
    src.write_text('1 2 3 red\n4 5 6 blue\n')
    ids=np.array([1]);write_subset(src,dst,ids)
    dst.write_text('4 5 6 green\n')
    with pytest.raises(CloudError): verify_output(src,dst,ids)


@pytest.mark.parametrize('ext',['las','laz'])
def test_extra_bytes_bounds_recomputed_without_changing_schema(tmp_path,ext):
    src,dst=tmp_path/'source.las',tmp_path/f'reduced.{ext}'
    cloud=make_las(src)
    # Neither original extrema is retained. Extra Bytes metadata payload must
    # change for its statistics while type/scale/offset and records stay exact.
    ids=np.array([3,7,12],dtype=np.uint64)
    write_subset(src,dst,ids)
    assert verify_output(src,dst,ids)['metadata_match']
    result=laspy.read(dst)
    descriptor=next(v for v in result.header.vlrs if v.user_id=='LASF_Spec' and v.record_id==4).extra_bytes_structs[0]
    np.testing.assert_array_equal(descriptor._raw_min(),[cloud.confidence[ids].min()])
    np.testing.assert_array_equal(descriptor._raw_max(),[cloud.confidence[ids].max()])
    assert result.points.array.tobytes()==cloud.points.array[ids].tobytes()


def test_extra_bytes_incorrect_output_bounds_detected(tmp_path):
    src,dst=tmp_path/'source.las',tmp_path/'reduced.las'
    make_las(src)
    ids=np.array([3,7,12],dtype=np.uint64)
    write_subset(src,dst,ids)
    with laspy.open(dst) as reader:
        header=reader.header
        descriptor=next(v for v in header.vlrs if v.user_id=='LASF_Spec' and v.record_id==4).extra_bytes_structs[0]
        descriptor._raw_max()[0]=123456.
    with open(dst,'r+b') as f:
        header.write_to(f)
    with pytest.raises(CloudError,match='최대값'):
        verify_output(src,dst,ids)
