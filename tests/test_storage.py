import json

import pytest

from pcreducer.contracts import CloudError, CloudInfo, JobConfig
from pcreducer.storage import plan_storage


N = 254_848_216
SOURCE_BYTES = 12_188_452_201
GIB = 1024 ** 3


def info(count=N, format='laz', record_bytes=191, metadata=None):
    return CloudInfo('source.' + format, format, count,
                     record_bytes=record_bytes, metadata=metadata or {})


def config(**kwargs):
    return JobConfig('source.laz', '/output', **kwargs)


def test_real_case_uses_phase_peak_and_about_twenty_gib_admission():
    plan = plan_storage(info(), config(n=10), SOURCE_BYTES, 'same')
    assert plan['cache_bytes'] == 40 * N
    assert plan['merge_peak_bytes'] == 80 * N
    assert plan['mandatory_work_bytes'] == 80 * N
    assert 19.9 < plan['required_free_bytes'] / GIB < 20.0
    assert plan['required_free_bytes'] < 24.03 * GIB
    assert plan['estimated_peak_bytes'] == max(plan['phase_peaks'].values())
    assert plan['estimated_peak_bytes'] < sum(plan['phase_peaks'].values())
    assert plan['phase_peaks']['write'] == plan['selected_ids_bytes'] + plan['output_estimate_bytes']
    assert plan['phase_peaks']['finalize'] == plan['output_estimate_bytes']
    json.dumps(plan, allow_nan=False)


def test_output_ratio_changes_estimate_but_not_global_sort_space():
    a = plan_storage(info(), config(n=2), SOURCE_BYTES, 'laz')
    b = plan_storage(info(), config(n=100), SOURCE_BYTES, 'laz')
    assert a['required_free_bytes'] == b['required_free_bytes']
    assert a['selected_ids_bytes'] > b['selected_ids_bytes']
    assert a['output_estimate_bytes'] > b['output_estimate_bytes']
    assert a['selection_is_estimate'] and b['selection_is_estimate']


def test_future_large_output_does_not_inflate_cache_admission():
    a = plan_storage(info(), config(), SOURCE_BYTES, 'laz')
    b = plan_storage(info(), config(), SOURCE_BYTES * 100, 'laz')
    assert a['required_free_bytes'] == b['required_free_bytes']
    assert b['estimated_peak_bytes'] > a['estimated_peak_bytes']
    assert b['write_required_free_bytes'] == b['write_reserve_bytes']


def test_las_uses_record_width_laz_uses_compression_reference():
    cloud = info(metadata={'output_header_bytes': 8192})
    las = plan_storage(cloud, config(), SOURCE_BYTES, '.las', selected_count=10_000)
    laz = plan_storage(cloud, config(), SOURCE_BYTES, '.laz', selected_count=10_000)
    assert las['output_estimate_bytes'] == 191 * 10_000 + 8192
    assert laz['output_estimate_bytes'] == (SOURCE_BYTES * 10_000 + N - 1) // N
    assert las['output_estimate_bytes'] > laz['output_estimate_bytes']
    assert not las['output_estimate_uncertain']
    assert laz['output_estimate_uncertain']
    assert las['write_required_free_bytes'] == las['output_estimate_bytes'] + las['write_reserve_bytes']
    assert laz['write_required_free_bytes'] == laz['write_reserve_bytes']
    assert las['required_free_bytes'] == laz['required_free_bytes']


def test_n_one_avoids_cache_and_keeps_ids_until_record_verification():
    plan = plan_storage(info(), config(n=1), SOURCE_BYTES, 'same')
    assert plan['passthrough']
    assert plan['cache_bytes'] == plan['merge_peak_bytes'] == 0
    assert plan['mandatory_work_bytes'] == N * 8
    assert plan['selected_ids_bytes'] == N * 8
    assert plan['selected_count'] == N
    assert not plan['selection_is_estimate']
    assert plan['phase_peaks']['write'] == N * 8 + SOURCE_BYTES
    assert plan['phase_peaks']['finalize'] == SOURCE_BYTES


def test_one_chunk_needs_no_duplicate_merge_generation():
    plan = plan_storage(info(count=99), config(chunk_points=100), 9000, 'laz')
    assert plan['cache_bytes'] == plan['merge_peak_bytes'] == 99 * 40
    assert plan['mandatory_work_bytes'] == 99 * 48
    assert plan['reserve_bytes'] == 256 * 1024 ** 2


def test_distance_mode_does_not_use_unrelated_ratio_setting():
    a = plan_storage(info(), config(mode='distance', n=1), SOURCE_BYTES, 'laz')
    b = plan_storage(info(), config(mode='distance', n=1000), SOURCE_BYTES, 'laz')
    assert a == b
    assert not a['passthrough']
    assert a['selection_is_estimate']
    assert a['selected_count'] == N


def test_actual_selected_count_replaces_target_estimates():
    estimated = plan_storage(info(), config(n=10), SOURCE_BYTES, 'las')
    actual = plan_storage(info(), config(n=10), SOURCE_BYTES, 'las', selected_count=17)
    assert actual['selected_count'] == 17
    assert actual['selected_ids_bytes'] == 136
    assert not actual['selection_is_estimate']
    assert actual['output_estimate_bytes'] == 17 * 191 + actual['header_estimate_bytes']
    assert actual['required_free_bytes'] == estimated['required_free_bytes']
    assert actual['write_required_free_bytes'] < estimated['write_required_free_bytes']


@pytest.mark.parametrize('format', ['ply', 'xyz', 'txt', 'csv'])
def test_text_and_ply_output_are_informational_estimates(format):
    plan = plan_storage(info(100, format, 12), config(n=4), 20_000, 'same')
    assert plan['output_estimate_bytes'] == 5000
    assert plan['output_estimate_uncertain']
    assert plan['write_required_free_bytes'] == plan['write_reserve_bytes']


def test_las_source_nonpoint_bytes_form_header_estimate():
    plan = plan_storage(info(100, 'las', 36), config(n=5), 3600 + 500, 'las', 20)
    assert plan['header_estimate_bytes'] == 500
    assert plan['output_estimate_bytes'] == 20 * 36 + 500
    assert plan['header_estimate_uncertain']


def test_invalid_selected_count_rejected():
    with pytest.raises(CloudError):
        plan_storage(info(), config(), SOURCE_BYTES, 'las', N + 1)
