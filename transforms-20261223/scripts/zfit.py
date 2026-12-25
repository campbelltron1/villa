"""Fit new_z = a*old_z + b between each Dec 23 volume and the original at sampled 128-voxel cubes; also the leftover x/y shift."""
import sys,os,json,re,urllib.request,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import shard as S
from concurrent.futures import ThreadPoolExecutor
from scipy import ndimage as ndi
def vols(s):
    t=urllib.request.urlopen(S.S3+'?list-type=2&delimiter=/&prefix=%s/volumes/'%s).read().decode(); return re.findall(r'<Prefix>([^<]+vcd3d\.zarr)/',t)
def shape(v): return json.load(urllib.request.urlopen(S.S3+v+'/0/zarr.json'))['shape']
f=lambda a:ndi.gaussian_filter(a.astype(np.float32),1.)-ndi.gaussian_filter(a.astype(np.float32),6.)
def block(v,z0,nz,y,x):
    p=[S.inner(v,(z0+i,y+j,x+k)) for i in range(nz) for j in (0,1) for k in (0,1)]; o=np.zeros((nz*64,128,128),np.uint8); q=iter(p)
    for i in range(nz):
        for j in (0,1):
            for k in (0,1):
                a=next(q)
                if a is not None: o[i*64:i*64+64,j*64:j*64+64,k*64:k*64+64]=a
    return o
def one(a):
    O,N,z,y,x=a; o=block(O,z,2,y,x)
    if (o==0).mean()>.02: return None
    w=block(N,z-3,8,y,x); o,w=f(o)[8:-8,10:-10,10:-10],f(w); T=len(o); best=None
    # FFT correlation of the inner old block against the wider new block, normalised by local energy at the peak
    sh=w.shape; c=np.fft.irfftn(np.conj(np.fft.rfftn(o,sh,axes=(0,1,2)))*np.fft.rfftn(w,axes=(0,1,2)),sh,axes=(0,1,2)); c=c[:sh[0]-T+1,:21,:21]
    p=np.unravel_index(c.argmax(),c.shape); e=w[p[0]:p[0]+T,p[1]:p[1]+108,p[2]:p[2]+108]; ncc=c[p]/np.sqrt((o**2).sum()*(e**2).sum()+1e-6); sub=[]
    for ax in range(3):
        i=p[ax]
        if 0<i<c.shape[ax]-1:
            l,m,h=(c[tuple(i+s if q==ax else p[q] for q in range(3))] for s in (-1,0,1)); i=i+(l-h)/(2*(l-2*m+h))
        sub.append(i)
    return [z*64+64,sub[0]-192-8,sub[1]-10,sub[2]-10,float(ncc)]
P_=os.path.dirname(os.path.abspath(__file__))+'/zfit.json'; R=json.load(open(P_)) if os.path.exists(P_) else {}
for s in sys.argv[1:]:
    v=vols(s); N=[q for q in v if '/20261223' in q and 'vctomo' in q]; 
    if not N: print(s,'no new'); continue
    N=N[0]; O=[q for q in v if '/2026' not in q and q.split('/')[-1].split('-')[1]==N.split('/')[-1].split('-')[1]]; O=O[0]; so,sn=shape(O),shape(N); cy,cx=so[1]//128,so[2]//128; r=so[1]//64//6
    jobs=[(O,N,int(z),cy+int(r*np.sin(t)),cx+int(r*np.cos(t))) for i,z in enumerate(np.linspace(.08,.92,20)*so[0]/64) for t in (i*2.4,i*2.4+3.14)]
    with ThreadPoolExecutor(5) as ex: m=np.array([q for q in ex.map(one,jobs) if q])
    g=m[m[:,4]>.5]; 
    if len(g)<6: print(s,so,sn,'few matches',len(g),len(m),flush=True); R[s]=dict(old=O,new=N,rows=m.tolist()); continue
    k=np.polyfit(g[:,0],g[:,1],1); e=g[:,1]-np.polyval(k,g[:,0]); h=abs(e)<3; k=np.polyfit(g[h,0],g[h,1],1); e=g[h,1]-np.polyval(k,g[h,0])
    print(s,so,sn,'n %d/%d/%d'%(h.sum(),len(g),len(m)),'new_z = %.6f z %+.2f'%(1+k[0],k[1]),'shift at 0/top %.1f %.1f'%(k[1],np.polyval(k,so[0])),'rms %.2f max %.2f'%(e.std(),abs(e).max()),'xy med %.2f %.2f max %.2f'%(*np.median(g[:,2:4],0),abs(g[h,2:4]).max()),'ncc med %.2f'%np.median(g[:,4]),flush=True)
    R[s]=dict(old=O,new=N,shape_old=so,shape_new=sn,a=1+k[0],b=k[1],rms=float(e.std()),rows=m.tolist())
    json.dump(R,open(os.path.dirname(os.path.abspath(__file__))+'/zfit.json','w'))
