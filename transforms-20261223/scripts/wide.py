"""Second measurement, whole width: 64 cubes per scroll at recorded x,y,z. Affine old = A*new + t is fitted on even heights and tested on odd heights.
Rule (fixed before running): publish a scroll only if the odd-height test has >= 10 points, median 3D error < 1 voxel and 95th percentile < 2 voxels."""
import sys,os,json,numpy as np
D=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,D); import shard as S
from concurrent.futures import ThreadPoolExecutor
from scipy import ndimage as ndi
f=lambda a:ndi.gaussian_filter(a.astype(np.float32),1.)-ndi.gaussian_filter(a.astype(np.float32),6.)
def block(v,z0,nz,y,x):
    o=np.zeros((nz*64,128,128),np.uint8)
    for i in range(nz):
        for j in (0,1):
            for k in (0,1):
                a=S.inner(v,(z0+i,y+j,x+k))
                if a is not None: o[i*64:i*64+64,j*64:j*64+64,k*64:k*64+64]=a
    return o
def one(q):
    O,N,z,y,x,sh,lvl=q; o=block(O,z,2,y,x)
    if (o==0).mean()>.1: return None
    z1=int((z*64+sh-20)//64); w=block(N,z1,4,y,x); o,w=f(o)[8:-8,10:-10,10:-10],f(w); T=len(o); s=w.shape
    c=np.fft.irfftn(np.conj(np.fft.rfftn(o,s,axes=(0,1,2)))*np.fft.rfftn(w,axes=(0,1,2)),s,axes=(0,1,2))[:s[0]-T+1,:21,:21]
    p=np.unravel_index(c.argmax(),c.shape); e=w[p[0]:p[0]+T,p[1]:p[1]+108,p[2]:p[2]+108]; ncc=c[p]/np.sqrt((o**2).sum()*(e**2).sum()+1e-6); sub=[]
    edge=any(p[a] in (0,c.shape[a]-1) for a in range(3))
    for a in range(3):
        i=p[a]
        if 0<i<c.shape[a]-1:
            l,m,h=(c[tuple(i+t if b==a else p[b] for b in range(3))] for t in (-1,0,1)); i=i+(l-h)/(2*(l-2*m+h))
        sub.append(float(i))
    old=[z*64+63.5,y*64+63.5,x*64+63.5]; new=[z1*64+sub[0]+(T-1)/2,y*64+sub[1]+53.5,x*64+sub[2]+53.5]
    return [lvl,*old,*new,float(ncc),int(edge)]
R=json.load(open(D+'/zfit.json')); P=D+'/tf/wide.json'; W=json.load(open(P)) if os.path.exists(P) else {}
for s in sys.argv[1:] or list(R):
    r=R[s]; so=r['shape_old']; cy,cx=so[1]//128,so[2]//128; js=[]
    for i,z in enumerate(np.linspace(.06,.94,16)*so[0]/64):
        for j in range(4):
            t=i*.7+j*np.pi/2; d=[.10,.20,.30,.38][(i+j)%4]*so[1]/64; js.append((r['old'],r['new'],int(z),int(cy+d*np.sin(t)),int(cx+d*np.cos(t)),(r['a']-1)*int(z)*64+r['b'],i))
    with ThreadPoolExecutor(5) as ex: m=np.array([q for q in ex.map(one,js) if q])
    g=m[(m[:,7]>.6)&(m[:,8]==0)]; fit,test=g[g[:,0]%2==0],g[g[:,0]%2==1]
    X=lambda a:np.c_[a[:,4:7],np.ones(len(a))]
    def lsq(a):
        k=np.ones(len(a),bool)
        for _ in range(3): M=np.linalg.lstsq(X(a)[k],a[k,1:4],rcond=None)[0]; k=np.linalg.norm(X(a)@M-a[:,1:4],axis=1)<4
        return M,int(k.sum())
    M,k=lsq(fit); e=np.linalg.norm(X(test)@M-test[:,1:4],axis=1); raw=np.linalg.norm(test[:,4:7]-test[:,1:4],axis=1)
    zo=np.linalg.norm(np.c_[(test[:,4]-r['b'])/r['a'],test[:,5:7]]-test[:,1:4],axis=1); Mf,kf=lsq(g)
    ok=len(test)>=10 and np.median(e)<1 and np.quantile(e,.95)<2
    W[s]=dict(ok=bool(ok),n=[len(js),len(m),len(g)],n_fit=len(fit),n_fit_used=k,n_test=len(test),test_med=float(np.median(e)),test_p95=float(np.quantile(e,.95)),test_max=float(e.max()),no_correction_med=float(np.median(raw)),z_line_med=float(np.median(zo)),M_fit=M.tolist(),M_all=Mf.tolist(),n_all_used=kf,rows=m.tolist())
    json.dump(W,open(P,'w')); print(s,{q:v for q,v in W[s].items() if q not in('rows','M_fit','M_all')},np.round(Mf.T,5).tolist(),flush=True)
