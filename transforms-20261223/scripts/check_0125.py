"""PHerc0125 only: compare our 20261223220532 -> 20250821151825 affine with villa's published 20261202110721 -> 20250821151825 (r1),
after measuring the shift between the two vc_tomography volumes directly with the same matcher."""
import sys,os,json,urllib.request,numpy as np
D=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,D); sys.argv=['x','NONE']
import shard as S
src=open(D+'/wide.py').read().split('R=json.load')[0]
g={'__file__':os.path.abspath(S.__file__)}; exec(src,g); one=g['one']
from concurrent.futures import ThreadPoolExecutor
V='PHerc0125/volumes/%s-masked-fast-q1-c64-v0.3.2.vcd3d.zarr'; D02=V%'20261202110721-9.362um-1.2m-113keV-vctomo-pag1000'; D23=V%'20261223220532-9.362um-1.2m-113keV-vctomo-pag1000'
js=[]
for i,z in enumerate(np.linspace(.08,.92,10)*20976/64):
    for j in range(2):
        t=i*.7+j*np.pi; d=[.10,.20,.30][(i+j)%3]*8387/64; js.append((D02,D23,int(z),int(65+d*np.sin(t)),int(65+d*np.cos(t)),0,i))
with ThreadPoolExecutor(5) as ex: m=np.array([q for q in ex.map(one,js) if q])
m=m[(m[:,7]>.6)&(m[:,8]==0)]; d=m[:,4:7]-m[:,1:4]
print('new23 - new02 (z,y,x): n',len(m),'median',np.median(d,0).round(3),'sd',d.std(0).round(3),'ncc',np.median(m[:,7]).round(3))
u='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0125/transforms/20261202110721-to-20250821151825-r1/fit/transform.json'
M=np.array(json.load(urllib.request.urlopen(u))['transformation_matrix'])          # xyz
r=json.load(open(D+'/tf/wide.json'))['PHerc0125']; A=np.array(r['M_all']).T; P=np.eye(3)[::-1]
O=np.c_[P@A[:,:3]@P,P@A[:,3]]                                                       # xyz
a=np.array(r['rows']); p23=a[:,4:7]; s=np.median(d,0); h=lambda q:np.c_[q[:,::-1],np.ones(len(q))]
off=h(p23-s)@M.T; ours=h(p23)@O.T; e=np.linalg.norm(off-ours,axis=1)
print('ours v villa r1 at our %d points: median %.2f max %.2f voxel; mean diff xyz'%(len(e),np.median(e),e.max()),(ours-off).mean(0).round(2))
print('raw matches v villa r1: median %.2f p95 %.2f'%tuple(np.quantile(np.linalg.norm(off-a[:,1:4][:,::-1],axis=1),[.5,.95])))
