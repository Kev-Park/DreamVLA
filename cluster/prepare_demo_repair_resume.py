"""Resume a stopped reconstruction fit from its closed progress checkpoint."""
from pathlib import Path
import argparse,json,shutil,hashlib
import numpy as np
from fit_demo_dreamcontrol_hands import write

def run(source,destination):
 candidates=[]
 for name,key,offset in [('repair_progress.npz','completed_frame',0),('repair_failed_frame.npz','failed_frame',-1)]:
  p=source/name
  if p.exists():
   state=np.load(p);candidates.append((int(state[key])+offset,p))
 assert candidates,'No closed progress or failed-frame archive exists'
 completed,progress=max(candidates,key=lambda item:item[0]);state=np.load(progress);destination.mkdir(parents=True,exist_ok=False)
 for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json']:
  if (source/name).exists():shutil.copy2(source/name,destination/name)
 (destination/'environment').symlink_to((source/'environment').resolve(),target_is_directory=True);shutil.copy2(source.parent/'shared_scene.json',destination.parent/'shared_scene.json')
 motion=dict(np.load(source/'g1_motion.npz'));q=state['qpos'];assert np.isfinite(q).all();motion.update(qpos=q,root_translation=q[:,:3],root_quaternion_wxyz=q[:,3:7],joint_positions=q[:,7:]);np.savez(destination/'g1_motion.npz',**motion)
 settings=json.loads((source/'manual_path_edits.json').read_text());settings['repair_start_frame']=completed+1;write(destination/'manual_path_edits.json',settings)
 write(destination/'resume_receipt.json',dict(source=str(source),completed_frame=completed,progress_sha256=hashlib.sha256(progress.read_bytes()).hexdigest(),scope='Resume owned stopped fit; full trajectory must be independently audited'))
 print('RESUME_PREPARED',str(destination),completed,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);a=p.parse_args();run(a.source.resolve(),a.destination.resolve())
