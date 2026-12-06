"""Move a static-object approach earlier without increasing joint velocities."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
import mujoco
from fit_demo_dreamcontrol_hands import kin,write

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--advance',type=int,required=True);a=p.parse_args()
s=json.loads((a.source/'manual_path_edits.json').read_text());end=s['contact_frame']
if not 0<a.advance<end:raise ValueError('Advance outside approach interval')
o=dict(np.load(a.source/'object_motion.npz'))
if not np.allclose(o['position'][:end+1],o['position'][0],atol=1e-10,rtol=0):raise ValueError('Cannot retime robot against a moving object')
if not np.allclose(o['quaternion_wxyz'][:end+1],o['quaternion_wxyz'][0],atol=1e-10,rtol=0):raise ValueError('Object orientation must remain fixed')
a.destination.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','object_motion.npz','hand_model.json','manual_path_edits.json','object_scene_audit.json']:
    if (a.source/name).exists():shutil.copy2(a.source/name,a.destination/name)
(a.destination/'environment').symlink_to((a.source/'environment').resolve(),target_is_directory=True)
shutil.copy2(a.source.parent/'shared_scene.json',a.destination.parent/'shared_scene.json')
motion=dict(np.load(a.source/'g1_motion.npz'));q=motion['qpos'].copy();mapping=np.arange(len(q));mapping[:end+1]=np.minimum(np.arange(end+1)+a.advance,end)
q=q[mapping]
m=mujoco.MjModel.from_xml_path(str(a.destination/'scene.xml'));d=mujoco.MjData(m);positions=[]
for f,pose in enumerate(q):
    d.qpos[:]=pose;d.mocap_pos[0]=o['position'][f];d.mocap_quat[0]=o['quaternion_wxyz'][f];kin(m,d);positions.append(d.xpos.copy())
motion.update(qpos=q,root_translation=q[:,:3],root_quaternion_wxyz=q[:,3:7],joint_positions=q[:,7:],body_positions=np.array(positions))
np.savez(a.destination/'g1_motion.npz',**motion)
write(a.destination/'retiming_receipt.json',dict(source=str(a.source),advance_frames=a.advance,source_frame_map=mapping.tolist(),approach_end=end,first_held_grasp_frame=end-a.advance,spatial_path_preserved=True,speed_increased=False,full_motion_validated=False,reason='Source visual comparison: robot bend was late; consume initial idle time rather than accelerate joint motion'))
print('RETIME_CANDIDATE_WRITTEN',flush=True)
