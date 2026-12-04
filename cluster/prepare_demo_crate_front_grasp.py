"""Author a reachable two-hand near-rim grasp with an explicitly mirrored arm guide."""
from pathlib import Path
import argparse,shutil,json
import numpy as np
import mujoco
from fit_demo_dreamcontrol_hands import write

def run(c):
 b=Path.home()/'kevin/eval_videos';src=b/f'demo_reconstruction_v12_crate_seeds5/clip{c:02d}';dst=b/f'demo_reconstruction_v12_crate_front_seeds/clip{c:02d}';dst.mkdir(parents=True,exist_ok=False)
 for p in src.iterdir():
  if p.is_file():shutil.copy2(p,dst/p.name)
 (dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True);shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
 m=mujoco.MjModel.from_xml_path(str(dst/'scene.xml'));motion=dict(np.load(dst/'g1_motion.npz'));q=motion['qpos']
 for l,r,sign in zip(range(16,23),range(30,37),[1,-1,-1,1,-1,1,-1]):q[:,m.jnt_qposadr[l]]=np.clip(q[:,m.jnt_qposadr[r]]*sign,*m.jnt_range[l])
 motion['joint_positions']=q[:,7:];np.savez(dst/'g1_motion.npz',**motion)
 settings=json.loads((dst/'manual_path_edits.json').read_text());settings.update(grasp_layout='front_rim',manual_arm_guide='Mirror the cleared right reach as a left-arm initialization; both hands grip the near rim, avoiding the table');write(dst/'manual_path_edits.json',settings);print('FRONT_SEED',c,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--clip',type=int,required=True);a=p.parse_args();run(a.clip)
