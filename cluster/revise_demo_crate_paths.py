"""Manually guide crate reach poses and move the box clear before lifting past the apron."""
from pathlib import Path
import argparse,json,shutil
import mujoco,numpy as np
from scipy.spatial.transform import Rotation
from fit_demo_dreamcontrol_hands import kin,write

def run(clip):
 b=Path.home()/'kevin/eval_videos';src=b/f'demo_reconstruction_v12_crate_seeds2/clip{clip:02d}';dst=b/f'demo_reconstruction_v12_crate_seeds4/clip{clip:02d}';dst.mkdir(parents=True,exist_ok=False)
 for p in src.iterdir():
  if p.is_file():shutil.copy2(p,dst/p.name)
 (dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True);shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
 m=mujoco.MjModel.from_xml_path(str(dst/'scene.xml'));d=mujoco.MjData(m);kin(m,d);g=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'table_top');R=d.geom_xmat[g].reshape(3,3);center=d.geom_xpos[g].copy();size=m.geom_size[g]
 o=dict(np.load(dst/'object_motion.npz'));q=dict(np.load(dst/'g1_motion.npz'));settings=json.loads((dst/'manual_path_edits.json').read_text());dims=np.array(json.loads((dst/'scene_parameters.json').read_text())['object']['dimensions'])
 initial_local=(o['position'][0]-center)@R;axis=int(np.argmin(size[:2]-np.abs(initial_local[:2])));normal=R[:,axis]*np.sign(initial_local[axis]);boundary=center@normal+size[axis]
 changes=[]
 for f in range(len(o['position'])):
  ro=Rotation.from_quat(o['quaternion_wxyz'][f,[1,2,3,0]]).as_matrix();extent=np.abs(normal@ro)@(dims/2+np.array([.008,.008,0]))
  top=o['position'][f,2]+dims[2]/2
  gate=np.clip((top-(o['position'][0,2]+dims[2]/2+.005))/.12,0,1);gate=gate*gate*(3-2*gate)
  shift=max(0,boundary+extent+.015-o['position'][f]@normal)*gate;o['position'][f]+=normal*shift;changes.append(shift)
 contact=settings['contact_frame'];approach=settings['approach_start'];pilot=np.load(b/f'demo_reconstruction_v12_crate_pilot3/clip{clip:02d}/g1_motion.npz')['qpos'][contact]
 velocity=np.zeros(m.nv);mujoco.mj_differentiatePos(m,velocity,1.,q['qpos'][contact],pilot)
 for f in range(len(q['qpos'])):
  gate=np.clip((f-approach)/(contact-approach),0,1);gate=gate*gate*(3-2*gate);lift=np.clip((o['position'][f,2]-o['position'][0,2])/.45,0,1);gate*=1-lift*lift*(3-2*lift)
  mujoco.mj_integratePos(m,q['qpos'][f],velocity,gate)
  for j in range(1,m.njnt):q['qpos'][f,m.jnt_qposadr[j]]=np.clip(q['qpos'][f,m.jnt_qposadr[j]],*m.jnt_range[j])
 q.update(root_translation=q['qpos'][:,:3],root_quaternion_wxyz=q['qpos'][:,3:7],joint_positions=q['qpos'][:,7:])
 np.savez(dst/'object_motion.npz',**o);np.savez(dst/'g1_motion.npz',**q)
 settings.update(independent_frames=True,manual_reach_pose=str(b/f'demo_reconstruction_v12_crate_pilot3/clip{clip:02d}'),object_clearance_normal=normal.tolist(),max_manual_object_shift_m=max(changes),route='Pull crate past nearest table end before lifting into apron height; geometry unchanged');write(dst/'manual_path_edits.json',settings)
 print('REVISED_CRATE',clip,max(changes),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--clip',type=int,required=True);a=p.parse_args();run(a.clip)
