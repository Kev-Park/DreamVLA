"""Run the validated published GEM pipeline on six complete source clips."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import torch
import cv2

root = Path.home() / 'kevin'
source = root / 'motion_extractors/GEM'
out = root / 'eval_videos/motion_extraction_20261217/gem_full'
out.mkdir(parents=True, exist_ok=True)
receipt = json.loads((root / 'eval_videos/motion_extraction_20261217/gem_smoke/checkpoint_validation.json').read_text())
assert receipt['passed']
seeded_entry = "import sys,random,numpy as np,torch,runpy;sys.path.insert(0,'scripts/demo');random.seed(0);np.random.seed(0);torch.manual_seed(0);runpy.run_path('scripts/demo/demo_smpl_hpe.py',run_name='__main__')"
for clip in range(1,7):
    video=root / f'incoming/demo_vid/clip{clip:02d}.mov'
    result=out / video.stem
    done=result/'numeric_validation.json'
    if done.exists():
        assert json.loads(done.read_text())['passed']
        continue
    cap=cv2.VideoCapture(str(video))
    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS);cap.release()
    assert count>0 and abs(fps-30)<0.01, (video,count,fps)
    result.mkdir(parents=True,exist_ok=True)
    attempt=1+len(list(result.glob('inference*.log')))
    with (result/f'inference_attempt{attempt:02d}.log').open('w') as log:
        subprocess.run([sys.executable,'-u','-c',seeded_entry,'--video',str(video),
            '--ckpt_path',str(root/'models/motion_gem/gem_smpl.ckpt'),
            '--output_root',str(out),'--static_cam','--no_render'],cwd=source,stdout=log,stderr=subprocess.STDOUT,check=True)
    data=torch.load(result/'smpl_params.pt',map_location='cpu',weights_only=True)
    shapes={}
    for group in ['body_params_incam','body_params_global']:
        for name,array in data[group].items():
            assert array.shape[0]==count and torch.isfinite(array).all(),(clip,group,name)
            shapes[f'{group}.{name}']=list(array.shape)
    kp=torch.load(result/'preprocess/vitpose.pt',map_location='cpu',weights_only=True)
    assert kp.shape==(count,17,3) and torch.isfinite(kp).all() and (kp[...,2]>0).any()
    h=hashlib.sha256()
    with video.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    done.write_text(json.dumps({'passed':True,'source':str(video),'source_sha256':h.hexdigest(),
        'frames':count,'fps':fps,'seed':0,'shapes':shapes,'confidence_mean':float(kp[...,2].mean()),
        'human_accuracy_reviewed':False,'retargeted':False},indent=2))
    print('FULL_CLIP_VALIDATED',video.stem,count,flush=True)
