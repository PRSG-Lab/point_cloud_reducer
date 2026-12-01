"""Streaming, lossless-record point cloud adapters.

No coordinate re-quantization is performed when writing a subset.  Coordinates
returned for spatial calculations are separate float64 arrays; complete source
records are copied on the final pass.
"""
from __future__ import annotations

import copy
import base64
import csv
import hashlib
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .contracts import Cancelled, CloudError, CloudInfo, TextOptions


def _noop(*args, **kwargs):
    return None


def _kind(path):
    ext = Path(path).suffix.lower().lstrip('.')
    if ext not in {'ply', 'las', 'laz', 'xyz', 'txt', 'csv'}:
        raise CloudError(f'지원하지 않는 확장자입니다: .{ext}')
    return ext


def _source(path):
    p = Path(path)
    if not p.is_file():
        raise CloudError(f'입력 파일이 없습니다: {p}')
    return p


def _check_xyz(xyz, context='입력'):
    if not np.isfinite(xyz).all():
        raise CloudError(f'{context}: NaN 또는 Inf 좌표가 있습니다.')


def _selection(ids):
    arr = np.asarray(ids)
    if arr.ndim != 1 or arr.dtype.kind not in 'iu':
        raise CloudError('선택 ID는 1차원 정수 배열이어야 합니다.')
    if arr.dtype.kind == 'i' and len(arr) and np.any(arr < 0):
        raise CloudError('선택 ID는 음수일 수 없습니다.')
    arr = arr.astype(np.uint64, copy=False)
    if len(arr) > 1 and np.any(arr[1:] <= arr[:-1]):
        raise CloudError('선택 ID는 중복 없이 오름차순이어야 합니다.')
    return arr


def _local_ids(ids, base, size):
    lo = int(np.searchsorted(ids, base))
    hi = int(np.searchsorted(ids, base + size))
    return (ids[lo:hi] - np.uint64(base)).astype(np.int64)


def _emit(progress, phase, message, ratio=None):
    event = {'type': 'stage', 'phase': phase, 'message': message}
    if ratio is not None:
        event['progress'] = float(ratio)
    progress(event)


_PLY_TYPES = {
    'char': 'i1', 'int8': 'i1', 'uchar': 'u1', 'uint8': 'u1',
    'short': 'i2', 'int16': 'i2', 'ushort': 'u2', 'uint16': 'u2',
    'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'uint32': 'u4',
    'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8',
}


@dataclass
class _PlyHeader:
    lines: list[bytes]
    offset: int
    count: int
    encoding: str
    dtype: np.dtype
    props: list[tuple[str, str]]
    vertex_line: int


def _ply_header(path):
    lines, props, encoding, count = [], [], None, None
    elements = []
    current = None
    vertex_line = -1
    with open(path, 'rb') as f:
        first = f.readline(1000)
        if first.rstrip(b'\r\n') != b'ply':
            raise CloudError('PLY 파일의 시작 서명이 올바르지 않습니다.')
        lines.append(first)
        while True:
            raw = f.readline(1_048_577)
            if not raw or sum(map(len, lines)) + len(raw) > 1_048_576:
                raise CloudError('PLY 헤더가 없거나 허용 크기를 초과했습니다.')
            lines.append(raw)
            try:
                parts = raw.decode('ascii').strip().split()
            except UnicodeDecodeError as e:
                raise CloudError('PLY 헤더는 ASCII여야 합니다.') from e
            if not parts:
                raise CloudError('PLY 헤더에 비어 있는 행이 있습니다.')
            tag = parts[0]
            if tag == 'end_header':
                if len(parts) != 1:
                    raise CloudError('잘못된 PLY end_header 행입니다.')
                break
            if tag in {'comment', 'obj_info'}:
                continue
            if tag == 'format':
                if encoding is not None or len(parts) != 3 or parts[2] != '1.0':
                    raise CloudError('PLY format 선언이 올바르지 않습니다.')
                encoding = parts[1]
                if encoding not in {'ascii', 'binary_little_endian', 'binary_big_endian'}:
                    raise CloudError(f'지원하지 않는 PLY 인코딩: {encoding}')
            elif tag == 'element':
                if len(parts) != 3:
                    raise CloudError('PLY element 선언이 올바르지 않습니다.')
                try:
                    n = int(parts[2])
                except ValueError as e:
                    raise CloudError('PLY element 개수가 정수가 아닙니다.') from e
                if not 0 <= n <= np.iinfo(np.int64).max:
                    raise CloudError('PLY element 개수가 허용 범위를 벗어났습니다.')
                current = parts[1]
                if current in [a for a, _ in elements]:
                    raise CloudError('PLY element 이름이 중복되었습니다.')
                elements.append((current, n))
                if current == 'vertex':
                    count = n
                    vertex_line = len(lines) - 1
                elif n != 0:
                    raise CloudError('면 또는 연결구조가 있는 PLY는 지원하지 않습니다. 점군 전용 PLY를 사용하세요.')
            elif tag == 'property':
                if current is None:
                    raise CloudError('PLY property가 element보다 먼저 선언되었습니다.')
                if current != 'vertex':
                    # Empty auxiliary elements, including face 0, are harmless.
                    continue
                if len(parts) != 3 or parts[1] == 'list':
                    raise CloudError('PLY vertex의 list 속성은 지원하지 않습니다.')
                typ, name = parts[1:]
                if typ not in _PLY_TYPES or name in [n for n, _ in props]:
                    raise CloudError('지원하지 않거나 중복된 PLY 속성이 있습니다.')
                props.append((name, typ))
            else:
                raise CloudError(f'지원하지 않는 PLY 헤더 항목: {tag}')
        offset = f.tell()
    if encoding is None or count is None or not all(x in [a for a, _ in props] for x in ('x', 'y', 'z')):
        raise CloudError('PLY에 format, vertex 또는 x/y/z 속성이 없습니다.')
    endian = '>' if encoding == 'binary_big_endian' else '<'
    dtype = np.dtype([(n, endian + _PLY_TYPES[t]) for n, t in props])
    if encoding != 'ascii':
        expected = offset + count * dtype.itemsize
        actual = os.path.getsize(path)
        if actual != expected:
            raise CloudError(f'PLY 헤더의 점 개수와 파일 길이가 다릅니다: 예상 {expected}, 실제 {actual}바이트')
    return _PlyHeader(lines, offset, count, encoding, dtype, props, vertex_line)


def _ply_ascii_row(raw, header, row):
    try:
        vals = raw.decode('ascii').strip().split()
    except UnicodeDecodeError as e:
        raise CloudError(f'PLY 데이터 {row}행에 ASCII가 아닌 값이 있습니다.') from e
    if len(vals) != len(header.props):
        raise CloudError(f'PLY 데이터 {row}행의 속성 개수가 헤더와 다릅니다.')
    xyz = [None, None, None]
    for value, (name, typ) in zip(vals, header.props):
        dtype = np.dtype(_PLY_TYPES[typ])
        try:
            if dtype.kind in 'iu':
                if not re.fullmatch(r'[+-]?\d+', value):
                    raise ValueError()
                v = int(value)
                bounds = np.iinfo(dtype)
                if not bounds.min <= v <= bounds.max:
                    raise ValueError()
            else:
                v = float(value)
                if math.isfinite(v) and abs(v) > np.finfo(dtype).max:
                    raise ValueError()
        except (ValueError, OverflowError) as e:
            raise CloudError(f'PLY 데이터 {row}행의 {name} 값이 자료형 범위를 벗어났습니다.') from e
        if name in ('x', 'y', 'z'):
            xyz[('x', 'y', 'z').index(name)] = v
    if not all(math.isfinite(float(v)) for v in xyz):
        raise CloudError(f'PLY 데이터 {row}행에 NaN/Inf 좌표가 있습니다.')
    # A PLY float property has float32 semantics even if its ASCII token has
    # additional decimal digits. Match the values seen by other PLY readers.
    return [float(np.asarray(xyz[i], dtype=header.dtype.fields[n][0])) for i, n in enumerate(('x', 'y', 'z'))]


def _ply_blocks(path, chunk_points, cancel):
    h = _ply_header(path)
    with open(path, 'rb') as f:
        f.seek(h.offset)
        if h.encoding != 'ascii':
            base = 0
            while base < h.count:
                cancel()
                m = min(chunk_points, h.count-base)
                raw = f.read(m*h.dtype.itemsize)
                if len(raw) != m*h.dtype.itemsize:
                    raise CloudError('PLY binary 레코드가 중간에서 잘렸습니다.')
                data = np.frombuffer(raw, dtype=h.dtype)
                xyz = np.column_stack([data[n] for n in ('x', 'y', 'z')]).astype(np.float64)
                _check_xyz(xyz, f'PLY 점 {base}')
                yield xyz, np.frombuffer(raw, dtype=f'V{h.dtype.itemsize}')
                base += m
        else:
            coords, raws = [], []
            for row in range(h.count):
                if row % 4096 == 0:
                    cancel()
                raw = f.readline()
                if not raw:
                    raise CloudError('PLY 실제 데이터 개수가 헤더보다 작습니다.')
                coords.append(_ply_ascii_row(raw, h, row+1))
                raws.append(raw)
                if len(coords) >= chunk_points:
                    yield np.asarray(coords, dtype=np.float64), raws
                    coords, raws = [], []
            while True:
                tail = f.read(65536)
                if not tail:
                    break
                cancel()
                if tail.strip():
                    raise CloudError('PLY 헤더의 개수보다 데이터가 많습니다.')
            if coords:
                yield np.asarray(coords, dtype=np.float64), raws


def _text_options(options):
    o = options or TextOptions()
    if o.delimiter not in {'auto', 'whitespace', 'tab', 'comma'}:
        raise CloudError('지원하지 않는 구분자 설정입니다.')
    if not isinstance(o.header_lines, int) or o.header_lines < 0:
        raise CloudError('헤더 행 수는 0 이상의 정수여야 합니다.')
    cols = (o.x_col, o.y_col, o.z_col)
    if any(not isinstance(c, int) or c < 0 for c in cols) or len(set(cols)) != 3:
        raise CloudError('X/Y/Z 열은 서로 다른 0 이상의 열 번호여야 합니다.')
    return o


def _text_records(path, options, cancel):
    o = _text_options(options)
    delim = o.delimiter
    width = None
    with open(path, 'rb') as f:
        seen_lines = 0
        for ln, raw in enumerate(f, 1):
            seen_lines = ln
            if ln % 4096 == 1:
                cancel()
            try:
                text = raw.decode('utf-8-sig' if ln == 1 else 'utf-8').rstrip('\r\n')
            except UnicodeDecodeError as e:
                raise CloudError(f'{ln}행: UTF-8 텍스트가 아닙니다.') from e
            if ln <= o.header_lines:
                if ln == 1 and re.fullmatch(r'\s*\d+\s*', text):
                    raise CloudError('첫 행이 점 개수인 PTS 형식은 지원하지 않습니다. 일반 XYZ로 변환하세요.')
                yield False, raw, None
                continue
            stripped = text.strip()
            if not stripped or (o.comment and stripped.startswith(o.comment)):
                yield False, raw, None
                continue
            if delim == 'auto':
                delim = 'comma' if ',' in text else ('tab' if '\t' in text else 'whitespace')
            try:
                if delim == 'whitespace':
                    fields = stripped.split()
                else:
                    fields = next(csv.reader([text], delimiter=',' if delim == 'comma' else '\t', strict=True))
                if width is None:
                    width = len(fields)
                if len(fields) != width or max(o.x_col, o.y_col, o.z_col) >= len(fields):
                    raise CloudError(f'{ln}행: 열 개수가 맞지 않거나 좌표 열이 없습니다.')
                xyz = [float(fields[c].strip()) for c in (o.x_col, o.y_col, o.z_col)]
            except (ValueError, csv.Error, StopIteration) as e:
                raise CloudError(f'{ln}행: 좌표가 숫자가 아니거나 CSV 행이 올바르지 않습니다.') from e
            if not all(math.isfinite(v) for v in xyz):
                raise CloudError(f'{ln}행: NaN 또는 Inf 좌표가 있습니다.')
            yield True, raw, xyz
        if seen_lines < o.header_lines:
            raise CloudError('설정한 헤더 행 수보다 파일 행 수가 작습니다.')


def _text_blocks(path, options, chunk_points, cancel):
    coords, raws = [], []
    for is_data, raw, xyz in _text_records(path, options, cancel):
        if not is_data:
            continue
        coords.append(xyz)
        raws.append(raw)
        if len(coords) >= chunk_points:
            yield np.asarray(coords, dtype=np.float64), raws
            coords, raws = [], []
    if coords:
        yield np.asarray(coords, dtype=np.float64), raws


def _archive_record(location, v=None, payload=None, reason='', include_payload=True):
    if v is not None:
        raw = getattr(v, '_pc_source_payload', None)
        if raw is None:
            raw = v.record_data_bytes()
    else:
        raw = payload
    raw = bytes(raw)
    description = v.description if v is not None else ''
    if isinstance(description, bytes):
        description = description.decode('utf-8', errors='replace')
    result = {'location': location, 'user_id': v.user_id if v is not None else None,
              'record_id': int(v.record_id) if v is not None else None,
              'description': description, 'reason': reason,
              'payload_sha256': hashlib.sha256(raw).hexdigest(), 'payload_bytes': len(raw)}
    if include_payload:
        result['payload_base64'] = base64.b64encode(raw).decode('ascii')
        record_header = getattr(v, '_pc_source_record_header', None) if v is not None else None
        if record_header is not None:
            result['record_header_base64'] = base64.b64encode(record_header).decode('ascii')
    return result


def _las_metadata_policy(header, cancel=_noop, include_payload=False):
    known = {'LASF_Projection': {2111, 2112, 34735, 34736, 34737},
             'LASF_Spec': {0, 3, 4}, 'laszip encoded': {22204}}
    result = {'vlrs': [], 'evlrs': [], 'archive': [], 'notes': [], 'crs': {}}
    crs_error = None
    try:
        result['crs'] = _crs_info(header)
    except Exception as e:
        crs_error = str(e)
        result['notes'].append('좌표계 메타데이터를 해석하지 못해 좌표 단위를 추론하지 않습니다.')
    malformed_projection = any(v.user_id == 'LASF_Projection' and
                               v.record_id in known['LASF_Projection'] and
                               type(v).__name__ == 'VLR'
                               for v in list(header.vlrs) + list(header.evlrs or []))
    if malformed_projection and crs_error is None:
        crs_error = 'LAS 좌표계 레코드의 구조를 해석할 수 없습니다.'
        result['crs'] = {}
        result['notes'].append('좌표계 메타데이터를 해석하지 못해 좌표 단위를 추론하지 않습니다.')
    for location, entries in (('vlr', header.vlrs), ('evlr', header.evlrs or [])):
        for v in entries:
            cancel()
            reason = None
            if v.user_id == 'LASF_Projection' and crs_error:
                reason = crs_error
            elif v.user_id not in known or v.record_id not in known[v.user_id]:
                reason = '축소 후 의미를 보장할 수 없는 사용자 정의 메타데이터'
            if reason:
                result['archive'].append(_archive_record(location, v, reason=reason, include_payload=include_payload))
            else:
                result[location + 's'].append(v)
    for attr in ('extra_header_bytes', 'extra_vlr_bytes'):
        cancel()
        raw = getattr(header, attr, b'')
        if raw:
            result['archive'].append(_archive_record(attr, payload=raw,
                reason='해석되지 않은 추가 헤더 바이트', include_payload=include_payload))
    if result['archive']:
        result['notes'].append(f'부가 메타데이터 {len(result["archive"])}개를 출력 점군에서 분리하여 결과 보고서에 원문 보관합니다.')
    return result


def _vlr_signature(vlrs):
    result = []
    for v in vlrs or []:
        if v.user_id == 'laszip encoded':
            continue
        payload = bytearray(v.record_data_bytes())
        if v.user_id == 'LASF_Spec' and v.record_id == 4:
            # Extra Bytes descriptors are 192-byte structures. Only their
            # optional min/max statistics change with a point subset; names,
            # types, no-data, scales, offsets and descriptions must match.
            if len(payload) % 192:
                raise CloudError('Extra Bytes 정의의 크기가 올바르지 않습니다.')
            for off in range(0, len(payload), 192):
                if payload[off+2] != 0:  # type 0 options is byte count, not flags
                    payload[off+3] &= ~6
                    payload[off+64:off+112] = bytes(48)
        result.append((v.user_id, int(v.record_id), v.description, hashlib.sha256(payload).hexdigest()))
    return result


def _new_extra_stats(header):
    states = []
    for v in list(header.vlrs) + list(header.evlrs or []):
        if v.user_id != 'LASF_Spec' or v.record_id != 4:
            continue
        for desc in getattr(v, 'extra_bytes_structs', []):
            if desc.data_type == 0:
                continue
            if not (desc.min_is_relevant() or desc.max_is_relevant()):
                continue
            long_type = desc._long_type()
            dims = desc.num_elements()
            bound = np.finfo(long_type) if np.dtype(long_type).kind == 'f' else np.iinfo(long_type)
            states.append({'desc': desc, 'name': desc.format_name(), 'flags': desc.options & 6,
                           'seen': np.zeros(dims, dtype=bool),
                           'min': np.full(dims, bound.max, dtype=long_type),
                           'max': np.full(dims, bound.min, dtype=long_type)})
    return states


def _grow_extra_stats(states, points):
    for state in states:
        desc = state['desc']
        values = points.array[state['name']]
        if values.ndim == 1:
            values = values[:, None]
        no_data = desc.no_data
        for i in range(desc.num_elements()):
            column = values[:, i]
            good = np.isfinite(column)
            if no_data is not None:
                good &= column != no_data[i]
            valid = column[good]
            if len(valid):
                state['seen'][i] = True
                state['min'][i] = min(state['min'][i], valid.min())
                state['max'][i] = max(state['max'][i], valid.max())


def _apply_extra_stats(states):
    for state in states:
        desc = state['desc']
        desc.options = (desc.options & ~6) | state['flags']
        if not state['seen'].all():
            # A descriptor has one relevance flag for all components. If any
            # component has no finite/non-no-data values, omit optional bounds.
            desc.options &= ~6
            continue
        if desc.min_is_relevant():
            desc._raw_min()[:] = state['min']
        if desc.max_is_relevant():
            desc._raw_max()[:] = state['max']


def _verify_extra_stats(states):
    for state in states:
        desc = state['desc']
        if not state['seen'].all():
            raise CloudError(f'Extra Bytes {state["name"]}의 유효하지 않은 최소/최대 통계가 있습니다.')
        if desc.min_is_relevant() and not np.array_equal(desc._raw_min(), state['min']):
            raise CloudError(f'Extra Bytes {state["name"]}의 최소값 통계가 잘못되었습니다.')
        if desc.max_is_relevant() and not np.array_equal(desc._raw_max(), state['max']):
            raise CloudError(f'Extra Bytes {state["name"]}의 최대값 통계가 잘못되었습니다.')


def _validate_las(reader):
    h = reader.header
    ver, fmt = str(h.version), h.point_format.id
    allowed = {'1.2': {0, 1, 2, 3}, '1.3': {0, 1, 2, 3}, '1.4': {0, 1, 2, 3, 6, 7, 8}}
    if ver not in allowed or fmt not in allowed[ver]:
        raise CloudError(f'지원하지 않는 LAS 버전/Point Format입니다: {ver} / {fmt}. Waveform은 지원하지 않습니다.')
    if not np.isfinite(h.scales).all() or np.any(np.asarray(h.scales) <= 0) or not np.isfinite(h.offsets).all():
        raise CloudError('LAS scale/offset이 올바르지 않습니다.')
    if int(getattr(h, 'start_of_waveform_data_packet_record', 0)) != 0:
        raise CloudError('Waveform 데이터가 있는 LAS/LAZ는 지원하지 않습니다.')
    # Custom metadata never prevents point processing. The metadata policy
    # separates unsupported records into the report before writing the subset.


def _unit(axis):
    factor = float(axis.unit_conversion_factor)
    if abs(factor-1.0) < 1e-13:
        return 'm'
    if abs(factor-0.3048) < 1e-13:
        return 'ft'
    if abs(factor-1200/3937) < 1e-13:
        return 'us-ft'
    return axis.unit_name or None


def _crs_info(h):
    try:
        crs = h.parse_crs()
    except Exception as e:
        raise CloudError(f'LAS 좌표계 메타데이터를 해석할 수 없습니다: {e}') from e
    if crs is None:
        return dict()
    axes = crs.axis_info
    horizontal = _unit(axes[0]) if len(axes) >= 2 and _unit(axes[0]) == _unit(axes[1]) else None
    vertical = _unit(axes[2]) if len(axes) >= 3 else None
    return dict(crs_wkt=crs.to_wkt(), horizontal_unit=horizontal, vertical_unit=vertical,
                is_geographic=bool(crs.is_geographic), is_geocentric=bool(crs.is_geocentric))


def _attach_source_vlr_payloads(path, header, cancel):
    """Keep the actual source bytes, including read-only known COPC objects.

    laspy parses known VLRs and some of them cannot serialize themselves; CRS
    serializers may also normalize their input. Archive data must come from
    the file rather than that round trip.
    """
    keep_without_archive = {'LASF_Spec': {0, 3, 4}, 'laszip encoded': {22204}}
    file_size = os.path.getsize(path)
    with open(path, 'rb') as source:
        source.seek(94)
        raw_size = source.read(2)
        if len(raw_size) != 2:
            raise CloudError('LAS 헤더 길이를 읽을 수 없습니다.')
        header_size = int.from_bytes(raw_size, 'little')
        for offset, entries, size, length_slice in (
                (header_size, header.vlrs, 54, slice(20, 22)),
                (header.start_of_first_evlr, header.evlrs or [], 60, slice(20, 28))):
            source.seek(offset)
            for v in entries:
                cancel()
                record_header = source.read(size)
                if len(record_header) != size:
                    raise CloudError('LAS 부가 메타데이터 헤더가 중간에서 잘렸습니다.')
                length = int.from_bytes(record_header[length_slice], 'little')
                if source.tell() + length > file_size:
                    raise CloudError('LAS 부가 메타데이터 길이가 파일 범위를 벗어났습니다.')
                if v.user_id in keep_without_archive and v.record_id in keep_without_archive[v.user_id]:
                    source.seek(length, 1)
                else:
                    payload = source.read(length)
                    if len(payload) != length:
                        raise CloudError('LAS 부가 메타데이터가 중간에서 잘렸습니다.')
                    v._pc_source_payload = payload
                    v._pc_source_record_header = record_header


def _las_reader(path, cancel=_noop):
    import laspy
    try:
        reader = laspy.open(path, mode='r', read_evlrs=True)
        _validate_las(reader)
        _attach_source_vlr_payloads(path, reader.header, cancel)
        if not reader.header.are_points_compressed:
            need = reader.header.offset_to_point_data + reader.header.point_count * reader.header.point_format.size
            if os.path.getsize(path) < need:
                raise CloudError('LAS 헤더의 점 개수보다 실제 데이터가 짧습니다.')
        return reader
    except (CloudError, Cancelled):
        if 'reader' in locals(): reader.close()
        raise
    except Exception as e:
        if 'reader' in locals(): reader.close()
        raise CloudError(f'LAS/LAZ 파일을 열 수 없습니다: {e}') from e


def _las_blocks(path, chunk_points, cancel):
    with _las_reader(path, cancel) as r:
        total = 0
        try:
            for points in r.chunk_iterator(chunk_points):
                cancel()
                xyz = np.column_stack((points.x, points.y, points.z)).astype(np.float64)
                _check_xyz(xyz, f'LAS 점 {total}')
                yield xyz, points
                total += len(points)
        except CloudError:
            raise
        except Exception as e:
            # Cancellation exceptions must pass through unchanged.
            from .contracts import Cancelled
            if isinstance(e, Cancelled): raise
            raise CloudError(f'LAS/LAZ 레코드를 읽을 수 없습니다: {e}') from e
        if total != r.header.point_count:
            raise CloudError('LAS 헤더의 점 개수와 실제 읽은 개수가 다릅니다.')


def _blocks(path, options, chunk_points, cancel):
    kind = _kind(path)
    if kind in {'las', 'laz'}:
        yield from _las_blocks(path, chunk_points, cancel)
    elif kind == 'ply':
        yield from _ply_blocks(path, chunk_points, cancel)
    else:
        yield from _text_blocks(path, options, chunk_points, cancel)


def inspect_cloud(path, text_options=None, cancel=_noop, progress=_noop):
    path = _source(path)
    kind = _kind(path)
    cancel()
    if kind in {'las', 'laz'}:
        with _las_reader(path, cancel) as r:
            h = r.header
            policy = _las_metadata_policy(h, cancel)
            actual_kind = 'laz' if h.are_points_compressed else 'las'
            info = CloudInfo(str(path), actual_kind, int(h.point_count), list(h.point_format.dimension_names),
                             record_bytes=h.point_format.size, **policy['crs'])
            info.metadata = {'version': str(h.version), 'point_format': h.point_format.id,
                             'scales': h.scales.tolist(), 'offsets': h.offsets.tolist(),
                             'bounds': [h.mins.tolist(), h.maxs.tolist()]}
            info.notes.extend(policy['notes'])
            info.metadata['archived_metadata'] = policy['archive']
            if kind != actual_kind:
                info.notes.append('확장자와 실제 압축 상태가 달라 파일 내부 정보를 기준으로 처리합니다.')
            return info
    count = 0
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    if kind == 'ply':
        h = _ply_header(path)
        fields = [n for n, _ in h.props]
        record_bytes = h.dtype.itemsize
        meta = {'encoding': h.encoding, 'properties': h.props}
    else:
        _text_options(text_options)
        fields = ['X', 'Y', 'Z', 'additional_columns_preserved']
        record_bytes = 0
        meta = {}
    for xyz, _ in _blocks(path, text_options, 100000, cancel):
        count += len(xyz)
        low = np.minimum(low, xyz.min(axis=0))
        high = np.maximum(high, xyz.max(axis=0))
        _emit(progress, 'inspect', f'입력 분석: {count:,}점')
    meta['bounds'] = [low.tolist(), high.tolist()] if count else None
    return CloudInfo(str(path), kind, count, fields, record_bytes=record_bytes, metadata=meta)


def iter_xyz(path, text_options=None, chunk_points=100000, cancel=_noop):
    _source(path)
    if not isinstance(chunk_points, int) or chunk_points < 1:
        raise CloudError('청크 크기는 1 이상의 정수여야 합니다.')
    for xyz, _ in _blocks(path, text_options, chunk_points, cancel):
        yield xyz


def _record_bytes(raw, ix=None):
    if hasattr(raw, 'array'):
        return raw.array.tobytes() if ix is None else raw.array[ix].tobytes()
    if isinstance(raw, np.ndarray):
        return raw.tobytes() if ix is None else raw[ix].tobytes()
    return b''.join(raw if ix is None else [raw[int(i)] for i in ix])


def _header_signature(path, text_options=None, cancel=_noop):
    kind = _kind(path)
    if kind in {'las', 'laz'}:
        with _las_reader(path, cancel) as r:
            h = r.header
            policy = _las_metadata_policy(h, cancel)
            return {'version': str(h.version), 'format': h.point_format.id,
                    'record_bytes': h.point_format.size,
                    'scales': h.scales.tolist(), 'offsets': h.offsets.tolist(),
                    'vlrs': _vlr_signature(policy['vlrs']), 'evlrs': _vlr_signature(policy['evlrs']),
                    'point_dtype': h.point_format.dtype().descr}
    if kind == 'ply':
        h = _ply_header(path)
        lines = list(h.lines)
        lines[h.vertex_line] = b'element vertex COUNT\n'
        return {'header': hashlib.sha256(b''.join(lines)).hexdigest(), 'encoding': h.encoding}
    # Non-data text rows (headers and comments) are copied, not interpreted.
    digest = hashlib.sha256()
    for is_data, raw, _ in _text_records(path, text_options, cancel):
        if not is_data:
            digest.update(raw)
    return {'nondata_sha256': digest.hexdigest()}


def write_subset(source, destination, selected_ids, text_options=None, cancel=_noop, progress=_noop):
    src, dest = _source(source), Path(destination)
    ids = _selection(selected_ids)
    if dest.exists():
        raise CloudError('출력 파일이 이미 존재합니다. 덮어쓰지 않습니다.')
    if src.resolve() == dest.resolve():
        raise CloudError('입력 파일과 출력 파일의 경로가 같습니다.')
    kind = _kind(src)
    # Temporary output paths may have .part suffixes. LAS vs LAZ is determined
    # by the last recognized extension, not the final temporary suffix.
    suffixes = [s.lower() for s in dest.suffixes]
    output_laz = '.laz' in suffixes
    digest = hashlib.sha256()
    written, base = 0, 0
    archived_metadata, metadata_warnings = [], []
    dest.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        if kind in {'las', 'laz'}:
            import laspy
            with _las_reader(src, cancel) as r:
                if len(ids) and int(ids[-1]) >= r.header.point_count:
                    raise CloudError('선택 ID가 입력 점 개수를 벗어났습니다.')
                header = copy.deepcopy(r.header)
                policy = _las_metadata_policy(header, cancel, include_payload=True)
                archived_metadata, metadata_warnings = policy['archive'], policy['notes']
                header.vlrs = laspy.vlrs.vlrlist.VLRList([v for v in policy['vlrs'] if v.user_id != 'laszip encoded'])
                evlrs = laspy.vlrs.vlrlist.VLRList(policy['evlrs'])
                header.evlrs = None
                header.extra_header_bytes = b''
                header.extra_vlr_bytes = b''
                if not any(v.user_id == 'LASF_Projection' and v.record_id == 2112 for v in list(header.vlrs) + list(evlrs)):
                    # laspy's boolean setter XORs when clearing, so use an
                    # explicit mask: a removed WKT record must not remain advertised.
                    header.global_encoding.value &= ~16
                with open(dest, 'xb') as target:
                    created = True
                    with laspy.open(target, mode='w', header=header, do_compress=output_laz, closefd=False) as writer:
                        extra_stats = _new_extra_stats(writer.header)
                        # Avoid relying on library-version-specific scalar or
                        # all-no-data bound updates; compute complete columns.
                        for state in extra_stats:
                            state['desc'].options &= ~6
                        for points in r.chunk_iterator(100000):
                            cancel()
                            xyz = np.column_stack((points.x, points.y, points.z))
                            _check_xyz(xyz, f'LAS 점 {base}')
                            ix = _local_ids(ids, base, len(points))
                            if len(ix):
                                subset = points[ix]
                                writer.write_points(subset)
                                _grow_extra_stats(extra_stats, subset)
                                digest.update(subset.array.tobytes())
                                written += len(ix)
                            base += len(points)
                            _emit(progress, 'write', f'결과 저장: {written:,}점', base/max(1, r.header.point_count))
                        if base != r.header.point_count:
                            raise CloudError('저장 중 LAS 입력 개수가 달라졌습니다.')
                        _apply_extra_stats(extra_stats)
                        if evlrs:
                            writer.write_evlrs(evlrs)
                    target.flush()
                    os.fsync(target.fileno())
        elif kind == 'ply':
            h = _ply_header(src)
            if len(ids) and int(ids[-1]) >= h.count:
                raise CloudError('선택 ID가 PLY 점 개수를 벗어났습니다.')
            lines = list(h.lines)
            newline = b'\r\n' if lines[h.vertex_line].endswith(b'\r\n') else b'\n'
            lines[h.vertex_line] = f'element vertex {len(ids)}'.encode('ascii') + newline
            with open(dest, 'xb') as f:
                created = True
                f.write(b''.join(lines))
                for xyz, raw in _ply_blocks(src, 100000, cancel):
                    ix = _local_ids(ids, base, len(xyz))
                    payload = _record_bytes(raw, ix)
                    f.write(payload)
                    digest.update(payload)
                    base += len(xyz)
                    written += len(ix)
                    _emit(progress, 'write', f'결과 저장: {written:,}점', base/max(1, h.count))
                f.flush(); os.fsync(f.fileno())
        else:
            with open(dest, 'xb') as f:
                created = True
                for is_data, raw, xyz in _text_records(src, text_options, cancel):
                    if not is_data:
                        f.write(raw)
                        continue
                    if written < len(ids) and base == int(ids[written]):
                        f.write(raw)
                        digest.update(raw)
                        written += 1
                    base += 1
                    if base % 100000 == 0:
                        _emit(progress, 'write', f'결과 저장: {written:,}점')
                f.flush(); os.fsync(f.fileno())
        if written != len(ids):
            raise CloudError(f'선택한 점 수와 저장한 점 수가 다릅니다: {len(ids)} / {written}')
        cancel()
    except BaseException:
        if created:
            try: dest.unlink()
            except OSError: pass
        raise
    return {'count': written, 'input_count': base, 'selected_records_sha256': digest.hexdigest(),
            'metadata_audit': {'point_records': 'preserved', 'coordinates': 'unchanged',
                               'header_counts_bounds': 'recomputed', 'external_indexes': 'not_copied',
                               'archived_metadata': archived_metadata,
                               'metadata_warnings': metadata_warnings}}


def _content_summary(path, text_options, ids, cancel, progress):
    count, base = 0, 0
    digest = hashlib.sha256()
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    returns = np.zeros(15, dtype=np.uint64)
    extra_stats = []
    if _kind(path) in {'las', 'laz'} and ids is None:
        with _las_reader(path, cancel) as reader:
            extra_stats = _new_extra_stats(reader.header)
    for xyz, raw in _blocks(path, text_options, 100000, cancel):
        ix = None if ids is None else _local_ids(ids, base, len(xyz))
        selected = xyz if ix is None else xyz[ix]
        if len(selected):
            low = np.minimum(low, selected.min(axis=0))
            high = np.maximum(high, selected.max(axis=0))
            count += len(selected)
            digest.update(_record_bytes(raw, ix))
            if hasattr(raw, 'array'):
                rr = np.asarray(raw.return_number)
                if ix is not None: rr = rr[ix]
                bc = np.bincount(rr.astype(np.int64), minlength=16)
                returns += bc[1:16].astype(np.uint64)
                if ids is None:
                    _grow_extra_stats(extra_stats, raw)
        base += len(xyz)
        _emit(progress, 'verify_records', f'원본 속성 검증: {base:,}점')
    if ids is not None and count != len(ids):
        raise CloudError('검증 중 선택 ID와 입력 레코드 수가 일치하지 않습니다.')
    if count:
        _verify_extra_stats(extra_stats)
    return {'count': count, 'sha256': digest.hexdigest(), 'mins': low, 'maxs': high, 'returns': returns}


def verify_output(source, destination, selected_ids, text_options=None, cancel=_noop, progress=_noop):
    ids = _selection(selected_ids)
    sk, dk = _kind(source), _kind(destination)
    if sk != dk and not ({sk, dk} <= {'las', 'laz'}):
        raise CloudError('검증할 입력과 출력의 형식이 다릅니다.')
    before = _content_summary(source, text_options, ids, cancel, progress)
    after = _content_summary(destination, text_options, None, cancel, progress)
    if before['count'] != after['count'] or before['sha256'] != after['sha256']:
        raise CloudError('출력 레코드가 선택한 원본 좌표/속성과 일치하지 않습니다.')
    if _header_signature(source, text_options, cancel) != _header_signature(destination, text_options, cancel):
        raise CloudError('출력의 좌표계·속성 정의 또는 메타데이터가 원본과 다릅니다.')
    if dk in {'las', 'laz'}:
        with _las_reader(destination, cancel) as r:
            h = r.header
            if _las_metadata_policy(h, cancel)['archive']:
                raise CloudError('출력 LAS에 분리 보관해야 할 부가 메타데이터가 남아 있습니다.')
            if h.point_count != after['count']:
                raise CloudError('출력 LAS 헤더의 점 개수가 잘못되었습니다.')
            if after['count']:
                if not np.allclose(h.mins, after['mins'], rtol=0, atol=0) or not np.allclose(h.maxs, after['maxs'], rtol=0, atol=0):
                    raise CloudError('출력 LAS 헤더의 좌표 범위가 잘못되었습니다.')
            expected = after['returns'][:len(h.number_of_points_by_return)]
            if not np.array_equal(h.number_of_points_by_return, expected):
                raise CloudError('출력 LAS 헤더의 반환차수별 점 개수가 잘못되었습니다.')
    cancel()
    return {'count': after['count'], 'selected_records_sha256': after['sha256'],
            'point_records_match': True, 'metadata_match': True, 'header_statistics_match': True}
