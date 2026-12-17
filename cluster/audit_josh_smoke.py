"""Validate saved optimized SMPL parameters and camera/depth arrays."""
import json
from pathlib import Path
import joblib
import numpy as np

root=Path.home()/'kevin/eval_videos/motion_extraction_20261217/josh_smoke'
dirs=list(root.glob('josh_*/scene.pkl'))
assert len(dirs)==1,dirs
scene=joblib.load(dirs[0])
shapes={}
for name in ['pred_cam','depth_hw','intrinsics','conf_hw']:
    x=np.asarray(scene[name])
    assert x.size and np.isfinite(x).all(),name
    shapes[name]=list(x.shape)
assert scene['pred_cam'].shape==(60,4,4)
tracks=[]
for p in dirs[0].parent.glob('hps_track_*.npy'):
    data=np.load(p,allow_pickle=True).item()
    for key in ['pred_rotmat','pred_shape','pred_trans']:
        assert np.isfinite(np.asarray(data[key])).all(),key
    frames=np.asarray(data['frame'])
    assert frames.tolist()==list(range(60)),frames
    r=np.asarray(data['pred_rotmat'])
    orth=float(np.max(np.abs(r @ r.swapaxes(-1,-2)-np.eye(3))))
    assert orth<1e-3,orth
    tracks.append({'file':str(p),'frames':len(frames),'rotation_orthogonality_max_error':orth})
assert tracks
report={'passed':True,'frames':60,'optimized_frame_indices':list(map(int,scene['img_idx'])),
        'scene_shapes':shapes,'tracks':tracks,'accuracy_evaluated':False,
        'image_preprocessing':'512x403 resized image and mask center-cropped to 512x400 patch grid',
        'optimization_recipe_changed':False}
(root/'numeric_validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
