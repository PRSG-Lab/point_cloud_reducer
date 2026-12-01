"""File-based spatial reducer. GUI-independent, bounded working memory."""
from dataclasses import asdict
from pathlib import Path
import gc
import ctypes
import errno
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import tempfile
import time
import traceback
import numpy as np
import psutil
from scipy.spatial import cKDTree
from . import __version__
from .contracts import JobConfig, CloudError, Cancelled
from . import formats
from .spatial import DTYPE, LIB, Sampler, merge_runs, stable_keys
from .storage import plan_storage

def _json_write(path,data):
    with open(path,'w',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())

def _sha(path,check=lambda:None):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        while True:
            check();block=f.read(8*1024*1024)
            if not block:break
            h.update(block)
    return h.hexdigest()

def _stat(path):
    s=Path(path).stat();return (s.st_size,s.st_mtime_ns,s.st_ino)

class Monitor:
    def __init__(self,cfg,emit):
        self.cfg=cfg;self.emit=emit;self.process=psutil.Process();self.peak=0;self.last=0
        self.outputdir=None;self.last_disk_check=0.;self.disk_reserve=64*1024**2;self.phase='setup'
    def check(self):
        if self.cfg.cancel_file and Path(self.cfg.cancel_file).exists():raise Cancelled('사용자가 취소했습니다.')
        rss=self.process.memory_info().rss;self.peak=max(self.peak,rss)
        if rss>self.cfg.memory_mb*1024**2:raise CloudError('작업 프로세스의 메모리 예산을 초과했습니다. 메모리 예산을 늘리거나 더 큰 간격을 지정하세요.')
        now=time.monotonic()
        if self.outputdir is not None and now-self.last_disk_check>=1:
            self.last_disk_check=now
            free=shutil.disk_usage(self.outputdir).free
            if free<self.disk_reserve:
                raise CloudError(f'처리 중 저장공간이 부족해졌습니다. 현재 여유 공간 {free/1024**3:.2f} GiB. 임시 결과를 정리합니다.')
    def stage(self,phase,message,progress=0,force=False):
        self.phase=phase;self.check();now=time.monotonic()
        if force or now-self.last>.12:
            self.emit({'type':'stage','file':self.cfg.input_path,'phase':phase,'message':message,'progress':max(0,min(1,float(progress)))})
            self.last=now

def _validate_config(c):
    if c.mode not in ('ratio','distance'):raise CloudError('지원하지 않는 축소 모드입니다.')
    if isinstance(c.n,bool) or not isinstance(c.n,int) or c.n<1:raise CloudError('n은 1 이상의 정수여야 합니다.')
    if not math.isfinite(c.radius) or c.radius<=0:raise CloudError('최소거리는 유한한 양수여야 합니다.')
    if not math.isfinite(c.tolerance) or not 0<=c.tolerance<=.5:raise CloudError('목표 허용오차는 0~50% 범위여야 합니다.')
    if not 1<=c.max_trials<=50:raise CloudError('거리 탐색 횟수는 1~50회여야 합니다.')
    if not 256<=c.memory_mb<=1048576:raise CloudError('메모리 예산은 256MB 이상이어야 합니다.')
    if not 1<=c.chunk_points<=1000000:raise CloudError('청크 크기는 1~1,000,000점 범위여야 합니다.')
    if not 0<=c.seed<2**64:raise CloudError('seed는 64비트 양의 정수 범위여야 합니다.')
    if c.output_format not in ('same','las','laz'):raise CloudError('출력 형식 설정이 잘못되었습니다.')

def check_coordinates(info,cfg):
    if info.is_geographic:raise CloudError('경위도 각도 좌표는 지원하지 않습니다. 길이 단위의 직교좌표로 변환한 파일을 사용하세요.')
    factors={'m':1.,'ft':.3048,'us-ft':1200/3937}
    def unit_factor(s):
        if s is None:return None
        v=str(s).lower().strip()
        if v in ('m','metre','meter','metres','meters'):return 1.
        if v in ('ft','foot','feet','international foot'):return .3048
        if v in ('us-ft','us survey foot','us survey feet','foot_us','u.s. survey foot'):return 1200/3937
        return None
    # Resolve full CRS axes, including compound CRS, rather than LAS scale.
    hf=unit_factor(info.horizontal_unit);vf=unit_factor(info.vertical_unit)
    if info.crs_wkt:
        from pyproj import CRS
        crs=CRS.from_user_input(info.crs_wkt)
        if crs.is_geographic:raise CloudError('경위도 좌표에서는 미터 공간 간격을 적용할 수 없습니다.')
        if not (crs.is_projected or crs.is_geocentric or crs.is_engineering or crs.is_compound):
            raise CloudError('지원되는 직교좌표계인지 확인할 수 없습니다.')
        axes=crs.axis_info
        if len(axes)>=2:
            hf=float(axes[0].unit_conversion_factor)
            if not math.isclose(hf,float(axes[1].unit_conversion_factor),rel_tol=1e-12):raise CloudError('X와 Y의 단위가 서로 다릅니다.')
        if len(axes)>=3:vf=float(axes[2].unit_conversion_factor)
    elif not cfg.confirm_cartesian:
        raise CloudError('CRS가 없습니다. 직교좌표 여부와 X/Y/Z 단위를 확인해 주세요.')
    requested=factors.get(cfg.unit)
    if cfg.unit not in (*factors,'custom'):raise CloudError('좌표 단위 설정이 잘못되었습니다.')
    if hf is not None:
        if requested is None or not math.isclose(hf,requested,rel_tol=1e-10):
            raise CloudError(f'입력 좌표계의 수평 단위({info.horizontal_unit or hf})와 선택한 단위({cfg.unit})가 다릅니다.')
    if vf is None:
        if not (cfg.confirm_z_unit or cfg.confirm_cartesian):raise CloudError('Z의 길이 단위를 확인해 주세요. 2D CRS만으로 높이 단위를 판단하지 않습니다.')
    elif hf is not None and not math.isclose(vf,hf,rel_tol=1e-10):raise CloudError('수평 좌표와 높이 Z의 단위가 서로 다릅니다.')
    elif requested is not None and not math.isclose(vf,requested,rel_tol=1e-10):raise CloudError('높이 Z 단위와 선택한 단위가 다릅니다.')

def _build_cache(source,info,cfg,work,mon):
    origin=None;lo=np.full(3,np.inf);hi=-lo;count=0;runs=[]
    mon.stage('cache','공간 탐색용 좌표 캐시를 생성합니다.',force=True)
    for xyz in formats.iter_xyz(source,cfg.text,cfg.chunk_points,mon.check):
        mon.check();xyz=np.asarray(xyz,dtype=np.float64)
        if xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all():raise CloudError('잘못된 XYZ 좌표 레코드입니다.')
        if not len(xyz):continue
        if origin is None:origin=xyz[0].copy()
        local=xyz-origin
        if not np.isfinite(local).all():raise CloudError('좌표 범위가 float64 계산 범위를 벗어났습니다.')
        lo=np.minimum(lo,local.min(axis=0));hi=np.maximum(hi,local.max(axis=0))
        a=np.empty(len(xyz),dtype=DTYPE);a['id']=np.arange(count,count+len(xyz),dtype=np.uint64)
        a['key']=stable_keys(a['id'],cfg.seed)
        for j,f in enumerate(('x','y','z')):a[f]=local[:,j]
        a.sort(order=('key','id'));path=work/f'run-{len(runs):06d}.bin';a.tofile(path);runs.append(path)
        count+=len(xyz);mon.stage('cache',f'좌표 캐시 {count:,} / {info.count:,}점',count/max(1,info.count))
    if count!=info.count:raise CloudError(f'헤더/분석 점 수 {info.count:,}와 실제 점 수 {count:,}가 다릅니다.')
    if not count:raise CloudError('입력 파일에 점이 없습니다.')
    generation=0
    while len(runs)>1:
        new=[]
        for begin in range(0,len(runs),48):
            mon.stage('sort','입력 순서 편향을 줄이는 전역 순서를 구성합니다.',begin/len(runs),True)
            group=runs[begin:begin+48];dest=work/f'merge-{generation}-{begin}.bin'
            if len(group)==1:group[0].rename(dest)
            else:
                merge_runs(group,dest,cfg.cancel_file,mon.check)
                for old in group:old.unlink()
            new.append(dest)
        runs=new;generation+=1
    cache=work/'coordinates.bin';runs[0].rename(cache)
    if cache.stat().st_size!=info.count*DTYPE.itemsize:raise CloudError('좌표 캐시의 레코드 개수가 입력과 다릅니다.')
    return cache,origin,lo,hi

def _coords(block):return np.column_stack((block['x'],block['y'],block['z']))

def _blocks(cache,chunk):
    if Path(cache).stat().st_size%DTYPE.itemsize:raise CloudError('좌표 캐시 레코드가 잘렸습니다.')
    with open(cache,'rb') as stream:
        while True:
            b=np.fromfile(stream,dtype=DTYPE,count=chunk)
            if not len(b):break
            yield b

def _sample(cache,n,r,cfg,mon,trial):
    mon.check()
    available=cfg.memory_mb*1024**2-mon.process.memory_info().rss
    # Conservative hash/vector allocation, leaving headroom for chunks and ID extraction.
    per_point=256 if LIB else 800
    limit=max(1,int((available*.65)/per_point))
    with Sampler(r,limit) as s:
        done=0
        for b in _blocks(cache,min(cfg.chunk_points,16384)):
            s.add(_coords(b),b['id']);done+=len(b)
            mon.stage('sample',f'거리 탐색 {trial} / {cfg.max_trials}회 · r={r:.9g} {cfg.unit}',done/n)
        if done!=n:raise CloudError('좌표 캐시 개수가 달라졌습니다.')
        ids=s.result()
    ids.sort();mon.check();return ids

def _next_radius(trials,k,minr,maxr,initial):
    valid=[t for t in trials if 'count' in t]
    if not valid:return initial if not trials else min(maxr,trials[-1]['radius']*2)
    best=min(valid,key=lambda t:(abs(t['count']-k),-t['radius']))
    # Prefer intervals actually straddling the target, but never assert monotonicity.
    pairs=[]
    for a in valid:
        for b in valid:
            if a['radius']<b['radius'] and (a['count']-k)*(b['count']-k)<0:
                pairs.append((abs(a['count']-k)+abs(b['count']-k),a,b))
    if pairs:
        _,a,b=min(pairs,key=lambda v:v[0]);candidate=math.sqrt(a['radius']*b['radius'])
    else:
        factor=max(.5,min(2.,math.sqrt(max(1,best['count'])/k)))
        if abs(factor-1)<.02:factor=1.04 if best['count']>k else .96
        candidate=best['radius']*factor
    candidate=min(maxr,max(minr,candidate))
    seen=[t['radius'] for t in trials]
    if any(abs(math.log(candidate/x))<1e-9 for x in seen):
        gaps=sorted(set([minr,maxr,*seen]))
        available=[(abs(math.log(b/a)),a,b) for a,b in zip(gaps,gaps[1:]) if b/a>1.00001]
        if not available:return None
        # Focus on the vicinity of the best evaluated result, then wider unexplored intervals.
        _,a,b=min(available,key=lambda v:abs(math.log(math.sqrt(v[1]*v[2])/best['radius']))-.05*v[0])
        candidate=math.sqrt(a*b)
    return candidate

def _search(cache,n,k,lo,hi,cfg,mon,work):
    extent=hi-lo;diag=float(np.linalg.norm(extent))
    magnitude=max(1.,float(np.max(np.abs(np.r_[lo,hi]))))
    numeric_min=max(np.spacing(magnitude)*32,magnitude/9e18*2,np.finfo(float).tiny*1e100)
    maxr=max(numeric_min*2,diag*1.00000001)
    dims=max(1,int(np.count_nonzero(extent>max(float(np.max(extent))*1e-8,numeric_min))))
    # Flat plane/line extents are handled without dividing by a zero volume.
    active=np.sort(extent)[-dims:]
    scale=float(np.exp(np.mean(np.log(np.maximum(active,numeric_min)))))
    initial=max(numeric_min,min(maxr,scale/(max(1,k)**(1/dims))))
    if k==1:initial=maxr
    trials=[];best=None;best_path=work/'selected.ids';r=cfg.radius if cfg.mode=='distance' else initial
    for i in range(1,(1 if cfg.mode=='distance' else cfg.max_trials)+1):
        mon.check()
        if r is None:break
        if r<numeric_min:raise CloudError(f'요청 간격은 좌표 정밀도 또는 셀 인덱스 범위보다 작습니다. 최소 {numeric_min:.9g} 이상을 사용하세요.')
        try:
            ids=_sample(cache,n,r,cfg,mon,i);m=len(ids);error=abs(m-k)/k
            t={'radius':float(r),'count':m,'error_ratio':error};trials.append(t)
            if best is None or (error,-r)<(best['error_ratio'],-best['radius']):ids.tofile(best_path);best=t.copy()
            del ids;gc.collect()
            if cfg.mode=='distance' or error<=cfg.tolerance:break
        except CloudError as e:
            if '메모리' not in str(e):raise
            trials.append({'radius':float(r),'error':str(e)})
            gc.collect()
        r=_next_radius(trials,k,numeric_min,maxr,initial)
    if best is None:raise CloudError('메모리 예산 내에서 거리 후보를 완료하지 못했습니다. 직접 거리 또는 메모리 예산을 조정하세요.')
    return best_path,best,trials,numeric_min

def _verify_geometry(cache,ids,r,cfg,mon,work,numeric_min):
    mon.stage('verify','출력 최소거리와 입력점 피복을 독립 검증합니다.',force=True)
    m=len(ids)
    # cKDTree plus coordinates/temporary queries must fit before allocating.
    need=m*100+min(cfg.chunk_points,100000)*120
    if mon.process.memory_info().rss+need>cfg.memory_mb*1024**2:
        raise CloudError('선택 결과의 전체 공간 검증에 필요한 메모리가 예산을 넘습니다. 예산을 늘려 다시 실행하세요.')
    xyz=np.empty((m,3),dtype=np.float64);filled=0
    n=Path(cache).stat().st_size//DTYPE.itemsize
    try:
        for b in _blocks(cache,cfg.chunk_points):
            mon.check();pos=np.searchsorted(ids,b['id']);mask=pos<m
            valid=np.where(mask)[0];mask[valid]=ids[pos[valid]]==b['id'][valid]
            xyz[pos[mask]]=_coords(b[mask]);filled+=int(mask.sum())
        if filled!=m:raise CloudError('선택한 원본 ID가 좌표 캐시와 일치하지 않습니다.')
        tree=cKDTree(xyz,copy_data=False)
        eps=max(numeric_min,r*1e-12)
        minimum=None;nearest=[]
        if m>1:
            mn=math.inf
            for begin in range(0,m,cfg.chunk_points):
                mon.check();dist,_=tree.query(xyz[begin:begin+cfg.chunk_points],k=2,workers=1)
                mn=min(mn,float(dist[:,1].min()))
                # Deterministic subsample only for distribution summaries; min is exhaustive.
                nearest.extend(dist[::max(1,m//10000),1].tolist())
            minimum=mn
            if mn<r-eps:raise CloudError(f'출력 간격 검증 실패: {mn:.12g} < {r:.12g} − {eps:.3g}')
        max_cover=0.
        done=0
        for b in _blocks(cache,cfg.chunk_points):
            mon.check();dist,_=tree.query(_coords(b),k=1,workers=1)
            max_cover=max(max_cover,float(dist.max()))
            done+=len(b);mon.stage('verify',f'입력점 피복 검증 {done:,} / {n:,}',done/n)
        if max_cover>r+eps:raise CloudError('입력점 피복 검증에 실패했습니다.')
        return {'verified':True,'minimum_distance':minimum,'max_input_to_output_distance':max_cover,'epsilon':eps,
                'nearest_quantiles_sample':np.quantile(nearest,[.05,.5,.95]).tolist() if nearest else None,
                'distribution_is_sampled':True,'pair_distance_check':'all output points','coverage_check':'all input points'}
    finally:pass

def _safe_target(folder,stem,extension):
    candidate=folder/f'{stem}{extension}';i=2
    while os.path.lexists(candidate) or os.path.lexists(candidate.with_name(candidate.name+'.report.json')):candidate=folder/f'{stem}_{i}{extension}';i+=1
    return candidate

def _publish_no_replace(source,target):
    try:
        os.link(source,target)
        return
    except FileExistsError:raise
    except OSError as first:
        # FAT/exFAT and some network volumes do not support hard links. Use an
        # exclusive rename, never a check-then-overwriting POSIX rename.
        if sys.platform=='win32':
            os.rename(source,target)  # Windows rename refuses an existing target.
            return
        if sys.platform=='darwin':
            libc=ctypes.CDLL(None,use_errno=True)
            call=getattr(libc,'renamex_np',None)
            if call is not None:
                call.argtypes=[ctypes.c_char_p,ctypes.c_char_p,ctypes.c_uint]
                call.restype=ctypes.c_int
                if call(os.fsencode(source),os.fsencode(target),4)==0:return  # RENAME_EXCL (macOS SDK sys/stdio.h)
                code=ctypes.get_errno()
                if code==errno.EEXIST:raise FileExistsError(code,os.strerror(code),str(target))
        raise CloudError('이 출력 파일시스템은 안전한 새 파일 확정을 지원하지 않습니다. 로컬 디스크의 다른 폴더를 선택하세요.') from first

def finalize_pending(report_path):
    report_path=Path(report_path).resolve();work=report_path.parent
    if not work.name.startswith('.pcr-') or report_path.name!='pending_report.json':raise CloudError('올바른 저장 대기 보고서가 아닙니다.')
    report=json.loads(report_path.read_text(encoding='utf-8'));data=work/Path(report['staged_file']).name
    if not report.get('validation_complete') or _sha(data)!=report['output_sha256']:raise CloudError('저장 대기 파일이 변경되었거나 검증되지 않았습니다.')
    folder=work.parent;ext=report['output_extension'];stem=report['output_stem']
    while True:
        target=_safe_target(folder,stem,ext)
        try:_publish_no_replace(data,target);break
        except FileExistsError:continue
    finalreport=target.with_name(target.name+'.report.json')
    report.update(status='success',output=str(target),report=str(finalreport),message='공간 축소와 검증을 완료했습니다.',target_met=report.get('target_met',False))
    report.pop('pending_report',None);report.pop('staged_file',None)
    try:
        with open(finalreport,'x',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    except Exception:
        if data.exists():target.unlink(missing_ok=True)
        else:os.replace(target,data)  # Preserve the validated candidate after an exclusive rename.
        raise
    shutil.rmtree(work)
    return report

def discard_pending(report_path):
    p=Path(report_path).resolve()
    if not p.parent.name.startswith('.pcr-') or p.name!='pending_report.json':raise CloudError('올바른 저장 대기 보고서가 아닙니다.')
    report=json.loads(p.read_text(encoding='utf-8'));shutil.rmtree(p.parent)
    return {'status':'discarded','file':report['file'],'message':'저장 대기 결과를 삭제했습니다.'}

def run_job(config,emit=lambda event:None):
    cfg=config if isinstance(config,JobConfig) else JobConfig.from_dict(config)
    start=time.monotonic();work=None;mon=Monitor(cfg,emit)
    result={'type':'result','file':cfg.input_path,'status':'error','output':None}
    try:
        _validate_config(cfg);mon.check();source=Path(cfg.input_path).expanduser().resolve(strict=True)
        before=_stat(source)
        outputdir=Path(cfg.output_dir).expanduser().resolve();outputdir.mkdir(parents=True,exist_ok=True)
        mon.stage('inspect','입력 형식과 좌표 정보를 점검합니다.',force=True)
        info=formats.inspect_cloud(source,cfg.text,mon.check,lambda d:mon.stage('inspect',str(d.get('message','입력 분석 중')),d.get('progress',0)))
        if not info.count:raise CloudError('입력 파일에 점이 없습니다.')
        if cfg.output_format!='same' and info.format not in ('las','laz'):raise CloudError('LAS↔LAZ 변환은 LAS/LAZ 입력에서만 지원합니다.')
        passthrough=cfg.mode=='ratio' and cfg.n==1
        if not passthrough and not LIB and info.count>200000:raise CloudError('네이티브 공간 엔진이 없습니다. scripts/build_native.py를 실행하세요. Python 엔진은 20만 점까지만 지원합니다.')
        if not passthrough:check_coordinates(info,cfg)
        n=int(info.count);target=max(1,n//cfg.n) if cfg.mode=='ratio' else n
        result.update(count=n,target=target)
        ext='.'+(cfg.output_format if cfg.output_format!='same' else info.format if info.format in ('las','laz') else source.suffix.lstrip('.').lower())
        stem=source.stem[:140]+(f'_spatial_1of{cfg.n}' if cfg.mode=='ratio' else f'_spatial_r{cfg.radius:.6g}')
        storage=plan_storage(info,cfg,source.stat().st_size,ext.lstrip('.'))
        free=shutil.disk_usage(outputdir).free
        result['storage_plan']=storage
        if free<storage['required_free_bytes']:
            raise CloudError(f'작업용 저장공간 부족: 현재 {free/1024**3:.2f} GiB, 정렬·임시 작업에 필요한 여유 공간 {storage["required_free_bytes"]/1024**3:.2f} GiB. 최종 출력 크기와는 별도입니다.')
        mon.outputdir=outputdir
        mon.stage('storage',f'작업용 여유 공간 {free/1024**3:.2f} GiB / 필요 {storage["required_free_bytes"]/1024**3:.2f} GiB · 출력 예상 {storage["output_estimate_bytes"]/1024**3:.2f} GiB',force=True)
        if _stat(source)!=before:raise CloudError('분석 중 입력 파일이 변경되었습니다.')
        mon.stage('fingerprint','입력 파일 식별정보를 계산합니다.',force=True);inputsha=_sha(source,mon.check)
        if _stat(source)!=before:raise CloudError('분석 중 입력 파일이 변경되었습니다.')
        work=Path(tempfile.mkdtemp(prefix='.pcr-',dir=outputdir))
        if passthrough:
            idpath=work/'selected.ids'
            with open(idpath,'wb') as f:
                for off in range(0,n,cfg.chunk_points):mon.check();np.arange(off,min(n,off+cfg.chunk_points),dtype=np.uint64).tofile(f)
            ids=np.memmap(idpath,mode='r',dtype=np.uint64);best={'radius':None,'count':n,'error_ratio':0.};trials=[]
            geometry={'verified':True,'minimum_distance':None,'max_input_to_output_distance':0.,'note':'n=1: 공간 간격 개선을 적용하지 않음'};origin=None
        else:
            cache,origin,lo,hi=_build_cache(source,info,cfg,work,mon)
            if _stat(source)!=before:raise CloudError('캐시 생성 중 입력 파일이 변경되었습니다.')
            idpath,best,trials,numeric_min=_search(cache,n,target,lo,hi,cfg,mon,work)
            ids=np.memmap(idpath,mode='r',dtype=np.uint64)
            geometry=_verify_geometry(cache,ids,best['radius'],cfg,mon,work,numeric_min)
            # Geometry no longer needs the full input cache. Reclaim this space
            # before creating the output rather than holding both simultaneously.
            cache.unlink()
        write_storage=plan_storage(info,cfg,source.stat().st_size,ext.lstrip('.'),selected_count=len(ids))
        storage['write_stage']=write_storage
        free=shutil.disk_usage(outputdir).free
        if free<write_storage['write_required_free_bytes']:
            raise CloudError(f'출력 저장공간 부족: 선택된 {len(ids):,}점 저장에 필요한 여유 공간 {write_storage["write_required_free_bytes"]/1024**3:.2f} GiB, 현재 {free/1024**3:.2f} GiB.')
        staged=work/('result'+ext)
        mon.stage('write','선택한 원본 레코드를 저장합니다.',force=True)
        audit=formats.write_subset(source,staged,ids,cfg.text,mon.check,lambda d:mon.stage('write',d.get('message','원본 속성 저장 중'),d.get('progress',0)))
        mon.stage('verify_file','저장 파일의 좌표와 속성을 다시 확인합니다.',force=True)
        verification=formats.verify_output(source,staged,ids,cfg.text,mon.check,lambda d:mon.stage('verify_file',d.get('message','파일 재검증'),d.get('progress',0)))
        ids._mmap.close();del ids
        with open(staged,'rb') as f:os.fsync(f.fileno())
        if _stat(source)!=before or _sha(source,mon.check)!=inputsha:raise CloudError('처리 도중 입력 파일이 변경되었습니다. 결과를 확정하지 않습니다.')
        outputsha=_sha(staged,mon.check)
        target_met=cfg.mode=='distance' or best['error_ratio']<=cfg.tolerance
        if cfg.mode=='distance':
            for trial in trials:
                if 'error_ratio' in trial:trial['error_ratio']=None
        report={**result,'status':'target_missed' if not target_met else 'success','count':n,'kept':best['count'],'target':target if cfg.mode=='ratio' else None,
                'radius':best['radius'],'error_ratio':best['error_ratio'] if cfg.mode=='ratio' else None,'retained_fraction':best['count']/n,
                'target_met':target_met,'unit':cfg.unit,'trials':trials,'config':asdict(cfg),'input_info':asdict(info),'input_sha256':inputsha,
                'output_sha256':outputsha,'input_bytes':source.stat().st_size,'output_bytes':staged.stat().st_size,
                'geometry':geometry,'record_audit':audit,'record_verification':verification,'validation_complete':True,
                'elapsed_seconds':time.monotonic()-start,'peak_rss_mb':mon.peak/1024**2,'engine':'C++17' if LIB else 'Python',
                'app_version':__version__,'algorithm_version':'spatial-greedy-splitmix64-v1','platform':platform.platform(),
                'numpy_version':np.__version__,'origin':origin.tolist() if origin is not None else None,
                'staged_file':staged.name,'output_stem':stem,'output_extension':ext,
                'message':'목표 비율 미충족. 검증된 현재 결과를 저장하거나 다시 탐색할 수 있습니다.' if not target_met else '완료'}
        pending=work/'pending_report.json';report['pending_report']=str(pending)
        # Keep only validated candidate and report; release caches even for an unattended pending result.
        for f in work.iterdir():
            if f!=staged:f.unlink()
        _json_write(pending,report)
        if target_met or cfg.allow_target_miss:
            mon.check();report=finalize_pending(pending);work=None
        else:work=None
        emit({**report,'type':'result'});return report
    except Cancelled:
        result.update(status='cancelled',message='작업을 취소했습니다. 원본 파일은 변경하지 않았습니다.')
    except Exception as e:
        result.update(status='error',message=str(e),error_type=type(e).__name__,
                      phase=mon.phase,error_path=os.fsdecode(e.filename) if getattr(e,'filename',None) is not None else None,
                      traceback=traceback.format_exc())
    finally:
        gc.collect()
        if work is not None:
            # Close memmaps before cleanup on Windows, including exception paths.
            for name in ('ids',):
                obj=locals().get(name)
                if isinstance(obj,np.memmap):
                    try:obj._mmap.close()
                    except Exception:pass
            shutil.rmtree(work,ignore_errors=True)
    result['elapsed_seconds']=time.monotonic()-start
    emit(result);return result
