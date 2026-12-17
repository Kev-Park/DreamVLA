"""Three-frame source/projection/alternate-view skeleton diagnostic, CPU only."""
import os
from pathlib import Path
import cv2
import numpy as np
import torch
from gem.utils.smplx_utils import make_smplx

root = Path.home() / 'kevin'
os.chdir(root / 'motion_extractors/GEM')
out = root / 'eval_videos/motion_extraction_20261217/gem_smoke'
data = torch.load(out / 'results/clip01_first60/smpl_params.pt', map_location='cpu', weights_only=True)
indices = [0, 30, 59]
body = make_smplx('supermotion_smpl24')
with torch.no_grad():
    xyz = body(**{k: v[indices] for k,v in data['body_params_incam'].items()}).numpy()
np.save(out / 'preview_camera_joints.npy', xyz)
parents = [-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19,20,21]
capture = cv2.VideoCapture(str(out / 'clip01_first60.mp4'))
rows=[]
for ordinal, index in enumerate(indices):
    capture.set(cv2.CAP_PROP_POS_FRAMES,index)
    ok, original = capture.read()
    assert ok
    h,w=original.shape[:2]
    K=data['K_fullimg'].numpy()
    if K.ndim==3: K=K[index]
    pts=xyz[ordinal]
    pixel=pts @ K.T
    pixel=pixel[:,:2]/pixel[:,2:]
    overlay=original.copy()
    side=np.full_like(original,245)
    centered=pts-pts[0]
    angle=np.pi/3
    rotation=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
    alternate=centered @ rotation.T
    side_pixel=alternate[:,:2]*(h/2.2)+[w/2,h/2]
    for panel, coords in [(overlay,pixel),(side,side_pixel)]:
        for j,p in enumerate(parents):
            if p>=0: cv2.line(panel,tuple(coords[p].astype(int)),tuple(coords[j].astype(int)),(30,160,240),4)
        for xy in coords: cv2.circle(panel,tuple(xy.astype(int)),5,(40,40,180),-1)
    panels=[]
    for panel,title in [(original,'Source'),(overlay,'Predicted 3D projected'),(side,'Alternate 3D view')]:
        small=cv2.resize(panel,(407,320))
        cv2.rectangle(small,(0,0),(407,25),(245,245,245),-1)
        cv2.putText(small,f'{title} | f{index}',(8,18),cv2.FONT_HERSHEY_SIMPLEX,.45,(20,20,20),1)
        panels.append(small)
    rows.append(np.hstack(panels))
capture.release()
assert cv2.imwrite(str(out/'three_frame_motion_preview.jpg'),np.vstack(rows))
print('GEM_3D_PREVIEW_READY',flush=True)
