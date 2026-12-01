"""JSON-lines worker protocol for the Qt GUI and unattended scripts."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import traceback
import uuid
import numpy as np
from .contracts import JobConfig, TextOptions, CloudError
from . import formats
from .engine import run_job, finalize_pending, discard_pending
from .spatial import stable_keys
from .diagnostics import get_log_path, log_event, log_exception

def emit(event):
    log_event(event)
    if event.get('status') == 'error':
        logfile = get_log_path()
        if logfile: event.setdefault('log_file', logfile)
    print(json.dumps(event,ensure_ascii=False,allow_nan=False),flush=True)

def preview(path,text):
    points=np.empty((0,3),dtype=np.float64);keys=np.empty(0,dtype=np.uint64);total=0
    for xyz in formats.iter_xyz(path,text,chunk_points=100000):
        ids=np.arange(total,total+len(xyz),dtype=np.uint64);total+=len(xyz)
        newkeys=stable_keys(ids,42);allkeys=np.r_[keys,newkeys];allpoints=np.vstack((points,xyz))
        keep=np.argpartition(allkeys,min(19999,len(allkeys)-1))[:20000]
        keys=allkeys[keep];points=allpoints[keep]
    emit({'type':'preview','file':str(path),'points':points.tolist(),'total':total,'sample_count':len(points)})

def main(argv=None):
    parser=argparse.ArgumentParser(description='Point Cloud Reducer worker')
    parser.add_argument('--config');parser.add_argument('--inspect');parser.add_argument('--preview');parser.add_argument('--text-json',default='{}')
    parser.add_argument('--finalize');parser.add_argument('--discard')
    args=parser.parse_args(argv)
    try:
        if args.finalize:emit({**finalize_pending(args.finalize),'type':'result'});return 0
        if args.discard:emit({**discard_pending(args.discard),'type':'result'});return 0
        if args.inspect or args.preview:
            opts=TextOptions(**json.loads(args.text_json))
            if args.preview:preview(args.preview,opts)
            else:
                info=formats.inspect_cloud(args.inspect,opts,progress=lambda ev:emit({**ev,'type':'stage','file':args.inspect}))
                emit({'type':'info','file':args.inspect,'info':asdict(info)})
            return 0
        if not args.config:parser.error('--config, --inspect, --preview, --finalize 또는 --discard가 필요합니다.')
        request=json.loads(Path(args.config).read_text(encoding='utf-8'));results=[]
        for item in request.get('jobs',[]):
            cfg=JobConfig.from_dict(item)
            if request.get('action')=='inspect':
                try:info=formats.inspect_cloud(cfg.input_path,cfg.text);emit({'type':'info','file':cfg.input_path,'info':asdict(info)})
                except Exception as e:
                    log_exception('inspect')
                    emit({'type':'result','file':cfg.input_path,'status':'error','message':str(e),
                          'error_type':type(e).__name__,'phase':'inspect',
                          'error_path':str(e.filename) if getattr(e,'filename',None) is not None else None})
            else:
                result=run_job(cfg,emit)
                if result.get('status') == 'error':
                    logfile = get_log_path()
                    if logfile: result.setdefault('log_file', logfile)
                results.append(result)
                if result['status']=='cancelled':break
        if results:
            folder=Path(request['jobs'][0]['output_dir'])
            if folder.is_dir():
                path=folder/f'batch_report_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:6]}.csv'
                columns=['file','status','count','target','kept','radius','error_ratio','output','report','pending_report','message',
                         'error_type','phase','error_path','log_file']
                try:
                    with path.open('x',encoding='utf-8-sig',newline='') as f:
                        writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(results)
                    emit({'type':'batch_report','path':str(path)})
                except OSError as e:emit({'type':'warning','message':f'배치 보고서 저장 실패: {e}'})
        return 0
    except Exception as e:
        log_exception('worker')
        emit({'type':'result','file':args.inspect or args.preview or '', 'status':'error','message':str(e),'error_type':type(e).__name__,
              'phase':'worker','error_path':str(e.filename) if getattr(e,'filename',None) is not None else None,
              'traceback':traceback.format_exc()})
        return 1

if __name__=='__main__':raise SystemExit(main())
