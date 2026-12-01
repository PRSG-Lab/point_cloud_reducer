"""Independent geometry invariants and external sort regression tests."""
from pathlib import Path
import math

import numpy as np
import pytest
from scipy.spatial.distance import cdist, pdist

from pcreducer import spatial
from pcreducer.contracts import CloudError, Cancelled, JobConfig


NATIVE = spatial.LIB


def reference_greedy(xyz, radius):
    chosen = []
    for i, p in enumerate(xyz):
        if all(math.dist(p, xyz[j]) >= radius for j in chosen):
            chosen.append(i)
    return np.asarray(chosen, dtype=np.uint64)


def run_sampler(monkeypatch, xyz, radius, chunk, native):
    with monkeypatch.context() as patch:
        patch.setattr(spatial, 'LIB', NATIVE if native else None)
        with spatial.Sampler(radius, limit=len(xyz)+1) as sample:
            for start in range(0, len(xyz), chunk):
                stop = min(len(xyz), start+chunk)
                sample.add(xyz[start:stop], np.arange(start, stop, dtype=np.uint64))
            return sample.result().copy()


@pytest.mark.parametrize('native', [False, True])
@pytest.mark.parametrize('chunk', [1,7,500])
def test_minimum_distance_coverage_and_reference(monkeypatch,native,chunk):
    if native and NATIVE is None:
        pytest.skip('native library not built')
    rng = np.random.default_rng(23043)
    xyz = np.vstack((rng.uniform(-2,2,(250,3)),np.zeros((12,3)),rng.uniform(-1,1,(70,3))))
    radius=.39
    chosen=run_sampler(monkeypatch,xyz,radius,chunk,native)
    np.testing.assert_array_equal(chosen,reference_greedy(xyz,radius))
    assert pdist(xyz[chosen]).min() >= radius-1e-14
    assert cdist(xyz,xyz[chosen]).min(axis=1).max() < radius+1e-14


@pytest.mark.parametrize('native',[False,True])
def test_neighbor_cells_and_multiple_points_in_same_cell(monkeypatch,native):
    if native and NATIVE is None: pytest.skip('native library not built')
    # The first two points belong to the same grid cell but are > r apart.
    # The third is in an adjacent cell but < r from the second.
    xyz=np.array([[0.,0.,0.],[.8,.8,0.],[1.01,.8,0.],[-1.01,.8,0.]])
    result=run_sampler(monkeypatch,xyz,1.,1,native)
    np.testing.assert_array_equal(result,[0,1,3])


@pytest.mark.parametrize('native',[False,True])
def test_exact_radius_boundary_and_adjacent_floats(monkeypatch,native):
    if native and NATIVE is None: pytest.skip('native library not built')
    xyz=np.array([[0.,0.,0.],[np.nextafter(1.,0.),0.,0.],[1.,0.,0.],[-1.,0.,0.],[2.,0.,0.],[-np.nextafter(2.,0.),0.,0.]])
    np.testing.assert_array_equal(run_sampler(monkeypatch,xyz,1.,2,native),[0,2,3,4])


@pytest.mark.parametrize('native',[False,True])
def test_radius_count_is_not_monotone(monkeypatch,native):
    if native and NATIVE is None: pytest.skip('native library not built')
    xyz=np.array([[0.,0.,0.],[1.1,0.,0.],[1.1,.9,0.],[1.1,-.9,0.]])
    np.testing.assert_array_equal(run_sampler(monkeypatch,xyz,1.,4,native),[0,1])
    np.testing.assert_array_equal(run_sampler(monkeypatch,xyz,1.2,1,native),[0,2,3])


@pytest.mark.parametrize('native',[False,True])
def test_tiny_finite_distances_use_stable_norm(monkeypatch,native):
    if native and NATIVE is None: pytest.skip('native library not built')
    xyz=np.array([[0.,0.,0.],[1e-200,0.,0.],[1.4e-200,0.,0.],[2e-200,0.,0.]])
    np.testing.assert_array_equal(run_sampler(monkeypatch,xyz,1e-200,2,native),[0,1,3])


@pytest.mark.parametrize('radius',[0.,-1.,math.nan,math.inf])
def test_invalid_radii_rejected(radius):
    with pytest.raises(CloudError): spatial.Sampler(radius,10)


@pytest.mark.parametrize('native',[False,True])
def test_index_overflow_rejected(monkeypatch,native):
    if native and NATIVE is None: pytest.skip('native library not built')
    with monkeypatch.context() as patch:
        patch.setattr(spatial,'LIB',NATIVE if native else None)
        with spatial.Sampler(1e-200,10) as sample:
            with pytest.raises(CloudError):
                sample.add(np.array([[1e100,0.,0.]]),np.array([0],dtype=np.uint64))


@pytest.mark.parametrize('native',[False,True])
def test_sampler_memory_limit_never_silently_drops_points(monkeypatch,native):
    if native and NATIVE is None: pytest.skip('native library not built')
    with monkeypatch.context() as patch:
        patch.setattr(spatial,'LIB',NATIVE if native else None)
        with spatial.Sampler(1.,1) as sample:
            with pytest.raises(CloudError):
                sample.add(np.array([[0.,0.,0.],[10.,0.,0.]]),np.array([0,1],dtype=np.uint64))


@pytest.mark.parametrize('native',[False,True])
@pytest.mark.parametrize('chunk',[1,13,80])
def test_external_merge_same_order_for_run_sizes(tmp_path,monkeypatch,native,chunk):
    if native and NATIVE is None: pytest.skip('native library not built')
    rows=np.zeros(80,dtype=spatial.DTYPE)
    rows['id']=np.arange(80,dtype=np.uint64)
    rows['key']=spatial.stable_keys(rows['id'],42)
    rows['x']=np.linspace(-100.,100.,80)
    rows['y']=rows['id']%7
    rows['z']=rows['id']%3
    expected=np.sort(rows,order=('key','id'))
    folder=tmp_path/'한글 경로';folder.mkdir()
    paths=[]
    for start in range(0,len(rows),chunk):
        p=folder/f'run {start}.bin'
        np.sort(rows[start:start+chunk],order=('key','id')).tofile(p)
        paths.append(p)
    out=folder/'합친 결과.bin'
    with monkeypatch.context() as patch:
        patch.setattr(spatial,'LIB',NATIVE if native else None)
        spatial.merge_runs(paths,out)
    assert out.read_bytes()==expected.tobytes()


@pytest.mark.parametrize('native',[False,True])
def test_external_merge_truncated_run_is_error(tmp_path,monkeypatch,native):
    if native and NATIVE is None: pytest.skip('native library not built')
    row=np.zeros(1,dtype=spatial.DTYPE)
    source=tmp_path/'truncated.bin';source.write_bytes(row.tobytes()+b'bad')
    with monkeypatch.context() as patch:
        patch.setattr(spatial,'LIB',NATIVE if native else None)
        with pytest.raises(CloudError):
            spatial.merge_runs([source],tmp_path/'out.bin')


def test_stable_keys_are_chunk_and_repeat_independent():
    ids=np.arange(1000,dtype=np.uint64)
    together=spatial.stable_keys(ids,42)
    separate=np.concatenate([spatial.stable_keys(ids[:123],42),spatial.stable_keys(ids[123:],42)])
    np.testing.assert_array_equal(together,separate)
    assert len(np.unique(together))==len(ids)
    assert not np.array_equal(together,spatial.stable_keys(ids,43))
