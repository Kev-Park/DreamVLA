"""Use the successfully approached crate pose sequence as a manual motion guide.

Clip06 retains its own scene, object path, timing and foot targets. Clip05 poses
only initialize its faster reach; this is not a replacement for collision audit.
"""
from pathlib import Path
import shutil,json,argparse
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation,Slerp
from fit_demo_dreamcontrol_hands import write

def run(c):
 b=Path.home()/'kevin/eval_videos';src=b/f'demo_reconstruction_v12_crate_seeds4/clip{c:02d}';dst=b/f'demo_reconstruction_v12_crate_seeds5/clip{c:02d}';dst.mkdir(parents=True,exist_ok=False)
 for p in src.iterdir():
  if p.is_file():shutil.copy2(p,dst/p.name)
 (dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True);shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
 motion=dict(np.load(dst/'g1_motion.npz'));guide=np.load(b/'demo_reconstruction_v12_crates1/clip05/g1_motion.npz')['qpos'];n=len(motion['qpos'])
 times=np.arange(n) if c==5 else PchipInterpolator([0,30,85,104,192,n-1],[0,45,110,132,216,len(guide)-1])(np.arange(n))
 q=PchipInterpolator(np.arange(len(guide)),guide,axis=0)(times);q[:,3:7]=Slerp(np.arange(len(guide)),Rotation.from_quat(guide[:,[4,5,6,3]]))(times).as_quat()[:,[3,0,1,2]]
 if c==6:q[:,:2]+=motion['qpos'][0,:2]-q[0,:2]
 motion.update(qpos=q,root_translation=q[:,:3],root_quaternion_wxyz=q[:,3:7],joint_positions=q[:,7:]);np.savez(dst/'g1_motion.npz',**motion)
 settings=json.loads((dst/'manual_path_edits.json').read_text());settings.update(independent_frames=False,manual_pose_guide='clip05 full1 demonstrated clear approach; time-warped for clip06 using its observed reach/lift/carry timing',pose_guide_only=True);write(dst/'manual_path_edits.json',settings);print('WARM_GUIDE_COMPLETE',c,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--clip',type=int,required=True);a=p.parse_args();run(a.clip)
