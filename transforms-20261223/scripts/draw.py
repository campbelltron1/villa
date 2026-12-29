import json,os,numpy as np
from PIL import Image,ImageDraw,ImageFont
D=os.path.dirname(os.path.abspath(__file__)); o=json.load(open(D+'/panel_out.json')); T=300; G=14; L=190; TOP=118
f=lambda s,b=False:ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial%s.ttf'%(' Bold' if b else ''),s)
W=L+3*T+3*G; Hh=TOP+len(o)*(T+G)+64; im=Image.new('RGB',(W,Hh),'white'); d=ImageDraw.Draw(im)
d.text((16,12),'Copying a position from an original volume to its Dec 23 volume',fill='black',font=f(24,True))
for i,t in enumerate(['Original volume','Dec 23, same voxel index','Dec 23, through our transform']): d.text((L+i*(T+G),66),t,fill='black',font=f(18,True))
for i,t in enumerate(['','lands on different material','same sheets, same place']): d.text((L+i*(T+G),90),t,fill='#555',font=f(16))
for r,(s,q) in enumerate(o.items()):
    z=np.load(f'{D}/panel_{s}.npz'); y=TOP+r*(T+G); d.text((16,y+8),s,fill='black',font=f(20,True))
    d.text((16,y+42),f"miss with no\ntransform:\n{q['miss_here']:.0f} voxels here\n({q['median_miss']:.0f} median)\n\nmatch to original:\n{q['corr_same_index']:.2f} same index\n{q['corr_transform']:.2f} transform",fill='#333',font=f(16),spacing=5)
    for i,k in enumerate('abd'):
        a=z[k]; lo,hi=np.percentile(a,[1,99]); g=Image.fromarray((np.clip((a-lo)/(hi-lo),0,1)*255).astype(np.uint8)).resize((T,T),Image.LANCZOS); x=L+i*(T+G); im.paste(g.convert('RGB'),(x,y))
        for v in (T//3,2*T//3): d.line((x,y+v,x+T,y+v),fill='#e8b000',width=1)
d.text((16,Hh-50),'Vertical cuts, 192 x 192 voxels, height runs down. Yellow lines mark the same rows in each panel. Spot per scroll: the test point whose',fill='#555',font=f(14))
d.text((16,Hh-30),'miss is closest to that scroll\'s median. "Match" is the correlation of the two pictures. Public CT, level 0. Each panel has its own contrast.',fill='#555',font=f(14))
im.save(D+'/dec23-transform-panels.png',optimize=True); print(im.size,os.path.getsize(D+'/dec23-transform-panels.png'))
