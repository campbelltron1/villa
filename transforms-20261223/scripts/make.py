"""wide.json (array-order z,y,x fits) -> transforms/<new>-to-<old>-r1/fit/transform.json in the bucket's layout (x,y,z, p_old = M @ [p_new, 1])."""
import json,os,sys,gzip,numpy as np
D=os.path.dirname(os.path.abspath(__file__)); W=json.load(open(sys.argv[1])); Z=json.load(open(sys.argv[2])); r=open(sys.argv[3],'rb').read()
meta=json.loads(gzip.decompress(r) if r[:2]==b'\x1f\x8b' else r)['samples']; sys.path.insert(0,sys.argv[4])
from transform_io import write_transform_json,read_transform_json
P=np.eye(3)[::-1]
for s,w in W.items():
    old,new=(Z[s][k].split('/')[-1].split('-')[0] for k in('old','new')); V=meta[s]['volumes']; lo,ln=V[old]['long_id'],V[new]['long_id']
    assert w['ok'] and V[old]['scan_id']==V[new]['scan_id'] and V[old]['properties']['shape']==Z[s]['shape_old']
    a=np.array(w['rows']); a=a[(a[:,7]>.6)&(a[:,8]==0)]; X=lambda b:np.c_[b[:,4:7],np.ones(len(b))]
    err=lambda b,M:np.linalg.norm(X(b)@np.array(M)-b[:,1:4],axis=1)
    k=err(a,w['M_all'])<4; assert k.sum()==w['n_all_used']; u=a[k]; t=a[a[:,0]%2==1]; h=err(t,w['M_fit'])
    assert abs(np.median(h)-w['test_med'])<1e-9
    A=np.array(w['M_all']).T; M=np.eye(4); M[:3,:3]=P@A[:,:3]@P; M[:3,3]=P@A[:,3]
    fit=dict(method='affine-least-squares',model='affine',parameters=12,selection='forced',landmark_pairs=int(len(u)),in_sample_rms=float(np.sqrt((err(u,w['M_all'])**2).mean())),held_out_rms=float(np.sqrt((h**2).mean())),
      source='phase correlation of 128^3 blocks (new vs published, level 0) at 16 heights x 4 positions, kept where the normalised correlation is above 0.6; held-out = every other height, %d points, scored with the fit from the remaining heights; the matrix uses all heights. Moving volume %s'%(len(t),ln))
    d=os.path.join(D,'..',s,f'{new}-to-{old}-r1','fit'); os.makedirs(d,exist_ok=True); f=d+'/transform.json'
    write_transform_json(f,lo,M,u[:,1:4][:,::-1].tolist(),u[:,4:7][:,::-1].tolist(),fit=fit)
    R,F,G=read_transform_json(f); F,G=np.array(F),np.array(G); q=np.linalg.norm((np.c_[G,np.ones(len(G))]@R.T)[:,:3]-F,axis=1); H=1-1/R[2,2]
    nz,ny,nx=V[new]['properties']['shape']; assert np.linalg.det(R[:3,:3])>0 and (F>=0).all() and (F<np.array(Z[s]['shape_old'])[::-1]).all() and (G<np.array([nx,ny,nz])).all()
    print('| %s | `%s` | `%s` | %.5f | %+.1f | %d | %.2f | %.2f | %.2f | %.1f |'%(s,new,old,R[2,2],R[2,3],len(u),np.median(h),np.quantile(h,.95),h.max(),w['no_correction_med']),'| rms in/out %.2f %.2f n_test %d reread %.2f'%(fit['in_sample_rms'],fit['held_out_rms'],len(t),np.median(q)))
