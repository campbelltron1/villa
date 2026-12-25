"""Read 64^3 inner chunks of a public vc-delta3d zarr v3 sharded volume by HTTP range (level 0)."""
import functools, struct, threading, time, urllib.error, urllib.request
import numpy as np, vc_delta3d
S3='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'; N=16; IDX=N**3*16+4; IN=64; SH=1024
def get(url, rng):
    for it in range(6):
        try: return urllib.request.urlopen(urllib.request.Request(url, headers={'Range':'bytes='+rng}), timeout=120).read()
        except urllib.error.HTTPError as e:
            if e.code in (403,404): return None
            if it==5: raise
        except Exception:
            if it==5: raise
        time.sleep(2*(it+1))
_i={}; _l=threading.Lock(); _k={}
def index(url):
    with _l: lk=_k.setdefault(url, threading.Lock())
    with lk:
        if url not in _i:
            b=get(url, '-%d'%IDX); assert b is None or len(b)==IDX, len(b)
            _i[url]=None if b is None else np.frombuffer(b[:-4],'<u8').reshape(N,N,N,2)
        return _i[url]
def inner(vol, k):
    """inner chunk k=(z,y,x) in units of 64 voxels, or None if absent"""
    if min(k)<0: return None
    url=S3+vol+'/0/c/'+'/'.join(str(i//N) for i in k); ix=index(url)
    if ix is None: return None
    o,n=(int(v) for v in ix[tuple(i%N for i in k)])
    if o==2**64-1: return None
    b=get(url,'%d-%d'%(o,o+n-1)); assert len(b)==n
    return np.frombuffer(vc_delta3d.decompress(b,IN**3),np.uint8).reshape(IN,IN,IN)
def chunk128(vol, k):
    """bytes of the 128^3 chunk k of the same grid, or None if every part is absent"""
    out=np.zeros((128,)*3,np.uint8); hit=False
    for i in np.ndindex(2,2,2):
        a=inner(vol, tuple(2*q+j for q,j in zip(k,i)))
        if a is not None: out[tuple(slice(j*64,j*64+64) for j in i)]=a; hit=True
    return out if hit else None
