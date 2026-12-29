"""Side by side: original slice, Dec 23 volume at the same voxel index, Dec 23 volume through the published transform.
Spot rule (fixed before looking): the held-out point (odd height) whose miss with no transform is closest to that scroll's median miss."""
import sys,os,json,numpy as np
D=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,D); import shard as S
from concurrent.futures import ThreadPoolExecutor
from scipy import ndimage as ndi
W=json.load(open(D+'/tf/wide.json')); R=json.load(open(D+'/zfit.json')); H=96
def box(v,lo,hi):
    lo=np.maximum(np.floor(lo).astype(int),0); hi=np.ceil(hi).astype(int); a,b=lo//64,(hi-1)//64+1; ks=[tuple(a+np.array(i)) for i in np.ndindex(*(b-a))]
    o=np.zeros((b-a)*64,np.uint8)
    with ThreadPoolExecutor(5) as ex:
        for k,c in zip(ks,ex.map(lambda k:S.inner(v,tuple(int(q) for q in k)),ks)):
            if c is not None: i=(np.array(k)-a)*64; o[i[0]:i[0]+64,i[1]:i[1]+64,i[2]:i[2]+64]=c
    return o,a*64
def samp(v,p):
    f=p.reshape(3,-1); o,a=box(v,f.min(1)-2,f.max(1)+3); return ndi.map_coordinates(o.astype(np.float32),p-a.reshape(3,*[1]*(p.ndim-1)),order=1)
ncc=lambda a,b:float(np.corrcoef(a.ravel(),b.ravel())[0,1])
out={}
for s in sys.argv[1:]:
    w=W[s]; m=np.array(w['rows']); g=m[(m[:,7]>.6)&(m[:,8]==0)]; t=g[g[:,0]%2==1]; miss=np.linalg.norm(t[:,4:7]-t[:,1:4],axis=1)
    q=t[np.argmin(abs(miss-np.median(miss)))]; c=np.round(q[1:4]); M=np.array(w['M_all']).T
    zz,xx=np.meshgrid(np.arange(-H,H),np.arange(-H,H),indexing='ij'); p=np.stack([c[0]+zz,np.full(zz.shape,c[1]),c[2]+xx]).astype(float)
    A=M[:,:3]; inv=np.linalg.inv(A); pn=np.tensordot(inv,p-M[:,3].reshape(3,1,1),axes=1)
    a,b,d=samp(R[s]['old'],p),samp(R[s]['new'],p),samp(R[s]['new'],pn)
    out[s]=dict(zyx=c.tolist(),miss_here=float(np.linalg.norm(q[4:7]-q[1:4])),median_miss=float(np.median(miss)),corr_same_index=ncc(a,b),corr_transform=ncc(a,d)); np.savez_compressed(f'{D}/panel_{s}.npz',a=a,b=b,d=d); print(s,out[s],flush=True)
json.dump(out,open(D+'/panel_out.json','w'),indent=1)
