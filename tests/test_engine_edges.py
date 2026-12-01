import errno
from pathlib import Path
import sys
import pytest
from pcreducer.engine import _safe_target, _publish_no_replace
from pcreducer.engine import run_job
from pcreducer.contracts import JobConfig

def test_existing_orphan_report_is_not_overwritten(tmp_path):
    report=tmp_path/'sample.xyz.report.json';report.write_text('previous')
    assert _safe_target(tmp_path,'sample','.xyz').name=='sample_2.xyz'
    assert report.read_text()=='previous'

def test_dangling_symlink_is_an_existing_output_name(tmp_path):
    link=tmp_path/'sample.xyz'
    try:link.symlink_to(tmp_path/'missing')
    except OSError:pytest.skip('Symlink creation unavailable')
    assert _safe_target(tmp_path,'sample','.xyz').name=='sample_2.xyz'
    assert link.is_symlink()

@pytest.mark.skipif(sys.platform not in ('darwin','win32'),reason='OS-exclusive rename fallback')
def test_exclusive_rename_when_hardlinks_unavailable(tmp_path,monkeypatch):
    import os
    source=tmp_path/'source.tmp';source.write_bytes(b'validated data')
    destination=tmp_path/'한글 결과.xyz'
    def unavailable(*args):raise OSError(errno.ENOTSUP,'no hardlinks')
    monkeypatch.setattr(os,'link',unavailable)
    _publish_no_replace(source,destination)
    assert destination.read_bytes()==b'validated data'
    source.write_bytes(b'new data')
    with pytest.raises(FileExistsError):_publish_no_replace(source,destination)
    assert destination.read_bytes()==b'validated data'
    assert source.read_bytes()==b'new data'

def test_cancel_after_selection_cleans_temporary_output(tmp_path):
    source=tmp_path/'input.xyz'
    source.write_text(''.join(f'{i%30} {i//30} 0 {i}\n' for i in range(900)))
    original=source.read_bytes();out=tmp_path/'out';flag=tmp_path/'cancel'
    cfg=JobConfig(str(source),str(out),mode='distance',radius=2,confirm_cartesian=True,cancel_file=str(flag))
    phases=[]
    def emit(event):
        phases.append(event.get('phase'))
        if event.get('phase')=='write':flag.touch()
    result=run_job(cfg,emit)
    assert result['status']=='cancelled',result
    assert 'write' in phases
    assert source.read_bytes()==original
    assert not list(out.iterdir())

def test_cache_is_released_before_output_is_written(tmp_path, monkeypatch):
    from pcreducer import formats
    source=tmp_path/'input.xyz'
    source.write_text(''.join(f'{i%30} {i//30} 0 {i}\n' for i in range(900)))
    real_write=formats.write_subset
    observed=[]
    def check_storage(source_path,destination,ids,*args,**kwargs):
        work=Path(destination).parent
        assert not (work/'coordinates.bin').exists()
        assert (work/'selected.ids').exists()
        observed.append(len(ids))
        return real_write(source_path,destination,ids,*args,**kwargs)
    monkeypatch.setattr(formats,'write_subset',check_storage)
    result=run_job(JobConfig(str(source),str(tmp_path/'out'),mode='distance',radius=2,confirm_cartesian=True))
    assert result['status']=='success',result
    assert observed==[result['kept']]
    assert result['storage_plan']['write_stage']['selected_count']==result['kept']

def test_disk_space_lost_after_preflight_stops_without_output(tmp_path, monkeypatch):
    import shutil
    source=tmp_path/'input.xyz';source.write_text('0 0 0\n1 0 0\n2 0 0\n')
    real=shutil.disk_usage(tmp_path)
    calls=[]
    def free_space(path):
        calls.append(path)
        return type(real)(real.total,real.used,10**12 if len(calls)==1 else 0)
    monkeypatch.setattr(shutil,'disk_usage',free_space)
    result=run_job(JobConfig(str(source),str(tmp_path/'out'),mode='distance',radius=1,confirm_cartesian=True))
    assert result['status']=='error',result
    assert '처리 중 저장공간' in result['message']
    assert not list((tmp_path/'out').iterdir())
    assert source.read_text()=='0 0 0\n1 0 0\n2 0 0\n'

def test_missing_input_reports_exact_path_and_traceback(tmp_path):
    missing=tmp_path/'missing.laz'
    result=run_job(JobConfig(str(missing),str(tmp_path/'out'),confirm_cartesian=True))
    assert result['status']=='error'
    assert result['error_type']=='FileNotFoundError'
    assert result['error_path']==str(missing)
    assert 'FileNotFoundError' in result['traceback']
    assert result['phase']=='setup'
