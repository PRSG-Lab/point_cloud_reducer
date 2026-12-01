"""Disk estimates based on files that coexist during each processing phase.

All sizes are additional bytes on the output volume. The source already exists
and is never copied. These estimates exclude operating-system swap, filesystem
allocation overhead and other processes. Free-space monitoring is the caller's
responsibility; compressed output estimates are never a reason to reject a job.
"""
from __future__ import annotations

from .contracts import CloudError


_MIB = 1024 ** 2
_CACHE_RECORD_BYTES = 40  # uint64 ordering key + uint64 ID + three float64 XYZ
_ID_BYTES = 8
_HEADER_FALLBACK_BYTES = 64 * 1024


def _integer(value, name, minimum=0):
    if isinstance(value, bool):
        raise CloudError(f'{name}은 정수여야 합니다.')
    try:
        number = int(value)
    except (ValueError, TypeError, OverflowError) as e:
        raise CloudError(f'{name}은 정수여야 합니다.') from e
    if number != value or number < minimum:
        raise CloudError(f'{name}은 {minimum} 이상의 정수여야 합니다.')
    return number


def _reserve(working_bytes):
    # Integer arithmetic avoids rounding errors for very large point clouds.
    return max(256 * _MIB, (working_bytes + 19) // 20)


def _header_estimate(info, input_bytes, count, record_bytes):
    metadata = info.metadata or {}
    if 'output_header_bytes' in metadata:
        return (_integer(metadata['output_header_bytes'], '출력 헤더 크기'),
                False, 'explicit_output_header')
    if 'header_bytes' in metadata:
        return (_integer(metadata['header_bytes'], '입력 헤더 크기'),
                True, 'input_header')
    if str(info.format).lower() == 'las' and record_bytes and input_bytes >= count * record_bytes:
        # Includes VLRs/EVLRs and padding. Unsupported metadata may be removed,
        # so this is a conservative output-header estimate, not an exact size.
        return input_bytes - count * record_bytes, True, 'input_nonpoint_bytes'
    return _HEADER_FALLBACK_BYTES, True, 'header_allowance'


def plan_storage(info, cfg, input_bytes, output_format, selected_count=None):
    """Return a JSON-serializable disk plan without reading files or free space.

    ``required_free_bytes`` is the admission check for cache construction and
    sampling. It does not include a prediction of future output size.

    After geometry verification, the caller deletes the cache while keeping the
    ID file through record writing/verification. ``write_required_free_bytes``
    therefore refers to *additional* space beyond that existing ID file. For
    LAS it includes the known-width record body; uncertain LAZ/text/PLY output
    sizes are informational and only require the reserve before writing.
    """
    count = _integer(info.count, '입력 점 개수')
    input_bytes = _integer(input_bytes, '입력 파일 크기')
    chunk_points = _integer(cfg.chunk_points, '청크 점 개수', 1)
    ratio = _integer(cfg.n, '축소 배수', 1)
    if cfg.mode not in ('ratio', 'distance'):
        raise CloudError('지원하지 않는 축소 모드입니다.')
    output_format = str(output_format).lower().lstrip('.')
    if output_format == 'same':
        output_format = str(info.format).lower().lstrip('.')
    if output_format not in {'las', 'laz', 'ply', 'xyz', 'txt', 'csv'}:
        raise CloudError('저장공간을 계산할 출력 형식이 올바르지 않습니다.')

    passthrough = cfg.mode == 'ratio' and ratio == 1
    if selected_count is not None:
        kept = _integer(selected_count, '선택 점 개수')
        if kept > count:
            raise CloudError('선택 점 개수가 입력 점 개수보다 많습니다.')
        selection_is_estimate, selection_basis = False, 'actual_selection'
    elif passthrough:
        kept = count
        selection_is_estimate, selection_basis = False, 'all_input_points'
    elif cfg.mode == 'ratio':
        kept = max(1, count // ratio) if count else 0
        selection_is_estimate, selection_basis = True, 'ratio_target'
    else:
        # A requested distance alone does not determine a retained count.
        kept = count
        selection_is_estimate, selection_basis = True, 'input_count_reference'

    cache_bytes = 0 if passthrough else count * _CACHE_RECORD_BYTES
    merge_peak_bytes = cache_bytes * (2 if count > chunk_points else 1)
    selected_ids_bytes = kept * _ID_BYTES
    # A one-chunk input needs no external merge, but sampling can still retain
    # all IDs. This upper bound adds at most one chunk's IDs in that case.
    mandatory_work_bytes = max(merge_peak_bytes, cache_bytes + count * _ID_BYTES)
    reserve_bytes = _reserve(mandatory_work_bytes)

    record_bytes = _integer(info.record_bytes, '점 레코드 크기')
    header_bytes, header_uncertain, header_basis = _header_estimate(
        info, input_bytes, count, record_bytes)
    if output_format == 'las':
        if record_bytes == 0 and kept:
            raise CloudError('LAS 점 레코드 크기를 확인할 수 없습니다.')
        output_estimate_bytes = kept * record_bytes + header_bytes
        output_estimate_uncertain = selection_is_estimate or header_uncertain
        output_basis = 'fixed_width_records_plus_header'
        write_precheck_basis = 'fixed_width_output_plus_reserve'
    else:
        # This is a reference estimate, not a compression guarantee. In
        # particular, thinning may change a LAZ file's bytes-per-point ratio.
        output_estimate_bytes = ((input_bytes * kept + count - 1) // count
                                 if count else 0)
        output_estimate_uncertain = True
        output_basis = ('input_bytes_per_point_compression_reference'
                        if output_format == 'laz' else 'input_size_ratio_reference')
        write_precheck_basis = 'reserve_only_uncertain_output'

    write_reserve_bytes = _reserve(output_estimate_bytes)
    write_required_free_bytes = write_reserve_bytes
    if output_format == 'las':
        write_required_free_bytes += output_estimate_bytes

    phase_peaks = {
        'cache': cache_bytes,
        'merge': merge_peak_bytes,
        'sample': cache_bytes + selected_ids_bytes,
        'geometry': cache_bytes + selected_ids_bytes,
        'write': selected_ids_bytes + output_estimate_bytes,
        'finalize': output_estimate_bytes,
    }
    notes = ['임시 캐시는 공간 검증 후 삭제하며 원본 파일은 복사하지 않습니다.',
             '최종 저장은 링크 또는 이름 변경이므로 출력 파일을 이중으로 계산하지 않습니다.']
    if selection_is_estimate:
        notes.append('선택 점 개수는 처리 전 참고값이며 실제 결과에 따라 갱신합니다.')
    if output_format == 'laz':
        notes.append('LAZ 출력 크기는 입력의 점당 바이트 수에 근거한 추정이며 압축률이 달라질 수 있습니다.')
    elif output_format != 'las':
        notes.append('텍스트·PLY 출력 크기는 입력 크기 비율에 근거한 추정입니다.')
    if cfg.mode == 'distance' and selected_count is None:
        notes.append('직접 거리 모드는 선택 점 개수를 미리 알 수 없어 입력 점 개수를 참고값으로 표시합니다.')

    return {
        'input_count': count,
        'selected_count': kept,
        'selection_is_estimate': selection_is_estimate,
        'selection_basis': selection_basis,
        'passthrough': passthrough,
        'cache_bytes': cache_bytes,
        'merge_peak_bytes': merge_peak_bytes,
        'selected_ids_bytes': selected_ids_bytes,
        'header_estimate_bytes': header_bytes,
        'header_estimate_uncertain': header_uncertain,
        'header_estimate_basis': header_basis,
        'output_estimate_bytes': output_estimate_bytes,
        'output_estimate_uncertain': output_estimate_uncertain,
        'output_estimate_basis': output_basis,
        'phase_peaks': phase_peaks,
        'estimated_peak_bytes': max(phase_peaks.values()),
        'mandatory_work_bytes': mandatory_work_bytes,
        'reserve_bytes': reserve_bytes,
        'required_free_bytes': mandatory_work_bytes + reserve_bytes,
        'write_reserve_bytes': write_reserve_bytes,
        'write_required_free_bytes': write_required_free_bytes,
        'write_precheck_basis': write_precheck_basis,
        'output_format': output_format,
        'notes': notes,
    }
