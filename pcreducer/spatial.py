"""Global minimum-distance sampler and bounded external merge."""
from pathlib import Path
import ctypes as C
import heapq
import math
import os
import sys
import numpy as np
from .contracts import CloudError, Cancelled

DTYPE=np.dtype([('key','<u8'),('id','<u8'),('x','<f8'),('y','<f8'),('z','<f8')])
def _library():
    path=Path(__file__).parent/'_native'/('spatial.dll' if sys.platform=='win32' else 'libspatial.dylib' if sys.platform=='darwin' else 'libspatial.so')
    try: lib=C.CDLL(str(path))
    except OSError: return None
    lib.pcr_create.argtypes=[C.c_double,C.c_uint64];lib.pcr_create.restype=C.c_void_p
    lib.pcr_add.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p,C.c_uint64];lib.pcr_add.restype=C.c_int
    lib.pcr_count.argtypes=[C.c_void_p];lib.pcr_count.restype=C.c_uint64
    lib.pcr_ids.argtypes=[C.c_void_p,C.c_void_p]
    lib.pcr_error.argtypes=[C.c_void_p];lib.pcr_error.restype=C.c_char_p
    lib.pcr_free.argtypes=[C.c_void_p]
    lib.pcr_merge.argtypes=[C.POINTER(C.c_char_p),C.c_int,C.c_char_p,C.c_char_p,C.c_void_p,C.c_int];lib.pcr_merge.restype=C.c_int
    return lib
LIB=_library()
def stable_keys(ids,seed):
    with np.errstate(over='ignore'):
        z=ids.astype(np.uint64)^np.uint64(seed)
        z=z+np.uint64(0x9e3779b97f4a7c15)
        z=(z^(z>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
        z=(z^(z>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
        return z^(z>>np.uint64(31))

class Sampler:
    def __init__(self,radius,limit):
        self.radius=float(radius); self.limit=limit; self.ptr=None;self.cells={};self.points=[];self.ids=[]
        if not math.isfinite(radius) or radius<=0: raise CloudError('거리는 유한한 양수여야 합니다.')
        if LIB:
            self.ptr=LIB.pcr_create(radius,limit)
            if not self.ptr: raise CloudError('공간 엔진을 초기화할 수 없습니다.')
    def add(self,xyz,ids):
        xyz=np.ascontiguousarray(xyz,dtype=np.float64);ids=np.ascontiguousarray(ids,dtype=np.uint64)
        if self.ptr:
            if LIB.pcr_add(self.ptr,xyz.ctypes.data,ids.ctypes.data,len(ids)):
                raise CloudError(LIB.pcr_error(self.ptr).decode('utf-8',errors='replace'))
            return
        r=self.radius
        for point,idx in zip(xyz,ids):
            c=tuple(math.floor(float(a)/r) for a in point)
            if max(abs(a) for a in c)>9.22e18: raise CloudError('공간 셀 인덱스 범위를 벗어난 거리입니다.')
            keep=True
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    for dz in (-1,0,1):
                        if any(math.dist(point,self.points[j])<r for j in self.cells.get((c[0]+dx,c[1]+dy,c[2]+dz),())):
                            keep=False;break
                    if not keep:break
                if not keep:break
            if keep:
                if len(self.ids)>=self.limit: raise CloudError('공간색인의 메모리 예산을 초과했습니다.')
                self.cells.setdefault(c,[]).append(len(self.points));self.points.append(tuple(point));self.ids.append(int(idx))
    def result(self):
        if self.ptr:
            out=np.empty(LIB.pcr_count(self.ptr),dtype=np.uint64);LIB.pcr_ids(self.ptr,out.ctypes.data);return out
        return np.asarray(self.ids,dtype=np.uint64)
    def close(self):
        if self.ptr: LIB.pcr_free(self.ptr);self.ptr=None
        self.cells.clear();self.points.clear();self.ids.clear()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

def merge_runs(paths,destination,cancel_file='',check=lambda:None):
    check()
    expected=0
    for p in paths:
        size=Path(p).stat().st_size
        if size%DTYPE.itemsize:raise CloudError('좌표 캐시 레코드가 잘렸습니다.')
        expected+=size
    if LIB:
        pp=(C.c_char_p*len(paths))(*(os.fsencode(p) for p in paths));err=C.create_string_buffer(1024)
        if LIB.pcr_merge(pp,len(paths),os.fsencode(destination),os.fsencode(cancel_file),err,len(err)):
            if err.value==b'CANCELLED':raise Cancelled()
            raise CloudError(err.value.decode('utf-8',errors='replace'))
    else:
        arrays=[np.memmap(p,mode='r',dtype=DTYPE) for p in paths]
        heap=[(int(a[0]['key']),int(a[0]['id']),j,0) for j,a in enumerate(arrays) if len(a)]
        heapq.heapify(heap)
        with open(destination,'wb') as output:
            block=np.empty(8192,dtype=DTYPE);n=0
            while heap:
                _,_,j,i=heapq.heappop(heap);block[n]=arrays[j][i];n+=1;i+=1
                if i<len(arrays[j]):q=arrays[j][i];heapq.heappush(heap,(int(q['key']),int(q['id']),j,i))
                if n==len(block):check();block.tofile(output);n=0
            block[:n].tofile(output)
        for a in arrays:a._mmap.close()
    if Path(destination).stat().st_size!=expected:raise CloudError('좌표 캐시 병합 개수가 일치하지 않습니다.')
    check()
