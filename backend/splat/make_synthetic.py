"""Synthetic test scene for train_splat.py: floor + textured wall seen from 14 sideways-moving cameras.

Usage: python splat/make_synthetic.py WORKDIR  then  python splat/train_splat.py WORKDIR
"""
import json, sys, numpy as np, cv2
from pathlib import Path
out = Path(sys.argv[1]); (out/'frames').mkdir(parents=True, exist_ok=True)
tex = None
rng = np.random.default_rng(1)
noise = (rng.random((1024,1024,1))*120).astype(np.uint8)
tex = sum(cv2.resize((rng.random((s,s,3))*255).astype(np.uint8),(1024,1024),interpolation=cv2.INTER_CUBIC).astype(float) for s in (8,32,128))/3; tex = np.clip((tex-tex.mean())*3+128,0,255).astype(np.uint8)
W,H,f = 640,360,500.0
for i in range(14):
    cx = -0.6 + 1.2*i/13; yaw = -0.15 + 0.3*i/13
    R = np.array([[np.cos(yaw),0,np.sin(yaw)],[0,1,0],[-np.sin(yaw),0,np.cos(yaw)]])  # cam->world rotation
    C = np.array([cx, 0, 0])
    v,u = np.mgrid[0:H,0:W]
    d = np.stack([(u-W/2)/f, (v-H/2)/f, np.ones_like(u,float)],-1) @ R.T
    tf = np.where(d[...,1]>1e-3, 1.4/np.maximum(d[...,1],1e-3), np.inf)   # floor y=1.4
    tw = np.where(d[...,2]>1e-3, (4-0)/np.maximum(d[...,2],1e-3), np.inf)  # wall z=4
    t = np.minimum(tf, tw); P = C + d*t[...,None]
    onw = tw < tf
    tu = np.where(onw, P[...,0]*200+512, P[...,0]*200+512).astype(int)%1024
    tv = np.where(onw, P[...,1]*200+300, P[...,2]*200).astype(int)%1024
    img = tex[tv,tu]
    depth = (t * (np.stack([(u-W/2)/f,(v-H/2)/f,np.ones_like(u,float)],-1)[...,2]))  # z in camera = t*1
    cv2.imwrite(str(out/'frames'/f'{i:02d}.png'), img)
    np.save(out/f'depth_{i:02d}.npy', depth.astype(np.float32))
np.save(out/'pnp_poses.npy', np.full((14,4,4), np.nan))
(out/'meta.json').write_text(json.dumps({"fx":f,"fy":f,"cx":W/2,"cy":H/2,"width":W,"height":H}))
