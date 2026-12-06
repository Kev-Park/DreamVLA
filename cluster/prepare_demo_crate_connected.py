"""Connect collision-checked crate poses; output is an unvalidated trajectory seed."""
import argparse,json,shutil
from pathlib import Path
import mujoco,numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation,Slerp
from fit_demo_dreamcontrol_hands import write,kin

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
src=a.source;dst=a.destination;base=src.parents[1];clip=int(src.name.removeprefix('clip'))
s=json.loads((src/'manual_path_edits.json').read_text());motion=dict(np.load(src/'g1_motion.npz'));q=motion['qpos'].copy()
contact=s['contact_frame'];pull=148 if clip==5 else 120;lift=180 if clip==5 else 166;place=234 if clip==5 else 218
seed_checks=[]
def pose(name,frame):
 folder=base/name/src.name;receipt=json.loads((folder/'wholebody_repair_audit.json').read_text())
 row=next(r for r in receipt['frames'] if r['frame']==frame)
 # These are optimization initializers, not accepted contact trajectories.
 # Keep the zero-overlap requirement; allow up to 2 mm rim proximity here.
 if row['max_penetration_m']>1e-8 or max(row['digit_surface_gaps_m'])>.002 or row['foot_error_m']>.002:
  raise RuntimeError(f'Invalid keypose: {folder}, frame{frame}')
 seed_checks.append(dict(source=str(folder),**row))
 return np.load(folder/'g1_motion.npz')['qpos'][frame].copy()
pickup=pose('demo_reconstruction_v12_crate_surface_pilot',contact)
pulled=pose('demo_reconstruction_v12_crate_pull_axis1_pilot2' if clip==5 else 'demo_reconstruction_v12_crate_pull_axis1_pilot3',pull)
raised=pose('demo_reconstruction_v12_crate_lift_axis1_pilot2',lift)
placed=pose('demo_reconstruction_v12_crate_placement_pilot5',place)
released=placed.copy()
model=mujoco.MjModel.from_xml_path(str(src/'scene.xml'))
for j in range(1,model.njnt):
 name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,j)
 if any(part in name for part in ['shoulder','elbow','wrist','hand']):released[model.jnt_qposadr[j]]=q[0,model.jnt_qposadr[j]]
times=[0,s['approach_start'],contact,s['object_waypoint_frames'][1],pull,lift,place,s['release_start'],s['release_end'],len(q)-1]
values=[q[0],q[0],pickup,pickup,pulled,raised,placed,placed,released,released]
# Remove duplicate endpoint times while preserving the last specified pose.
keys=dict(zip(times,values));times=sorted(keys);values=np.array([keys[t] for t in times]);t=np.arange(len(q))
q=PchipInterpolator(times,values,axis=0)(t)
q[:,3:7]=Slerp(times,Rotation.from_quat(values[:,[4,5,6,3]]))(t).as_quat()[:,[3,0,1,2]]
dst.mkdir(parents=True,exist_ok=False)
for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','object_motion.npz','hand_model.json','object_scene_audit.json']:
 if (src/name).exists():shutil.copy2(src/name,dst/name)
(dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True);shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
motion['qpos']=q;np.savez(dst/'g1_motion.npz',**motion)
data=mujoco.MjData(model);kin(model,data)
table=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'table_top')
table_R=data.geom_xmat[table].reshape(3,3).copy();table_center=data.geom_xpos[table].copy();table_half=model.geom_size[table].copy()
grasp=json.loads((base/'demo_dreamcontrol_grasp_geometry2/rail_enclosure_axisz.json').read_text())['best']
offset=np.array(grasp['object_center_in_wrist']);guides=[];rotations=[]
for side in ['right','left']:
 hand=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,side+'_wrist_yaw_link');off=offset*(np.array([1,-1,1]) if side=='left' else 1)
 endpoints=[];rots=[]
 for key in [values[0],pickup]:
  data.qpos[:]=key;kin(model,data);rot=data.xmat[hand].reshape(3,3);endpoints.append(data.xpos[hand]+rot@off);rots.append(rot.copy())
 start,goal=endpoints
 # Initial hands can be over the tabletop. Keeping their initial XY while
 # lowering sends the guide through it. Route across the nearest edge above
 # the surface, then descend outside the actual oriented table footprint.
 goal_local=(goal-table_center)@table_R
 edge_axis=int(np.argmin(np.abs(table_half[:2]-np.abs(goal_local[:2]))))
 edge_sign=1 if goal_local[edge_axis]>=0 else -1
 outside_local=(start-table_center)@table_R
 outside_local[edge_axis]=edge_sign*(table_half[edge_axis]+.15)
 outside=table_center+table_R@outside_local
 outside[2]=max(start[2],table_center[2]+table_half[2]+.12)
 middle=outside.copy();middle[2]=min(.38,goal[2]+.08)
 edge_frame=s['approach_start']+int(.25*(contact-s['approach_start']))
 lower_frame=s['approach_start']+int(.6*(contact-s['approach_start']))
 guides.append(PchipInterpolator([0,s['approach_start'],edge_frame,lower_frame,contact,len(q)-1],[start,start,outside,middle,goal,goal],axis=0)(t))
 blend=np.clip((t-s['approach_start'])/(contact-s['approach_start']),0,1)
 rotations.append(Slerp([0,1],Rotation.from_matrix(np.stack(rots)))(blend).as_matrix())
np.savez(dst/'approach_wrist_targets.npz',positions=np.stack(guides,axis=1),rotations=np.stack(rotations,axis=1),scope='Move above nearest table edge with 15cm horizontal clearance, lower outside its measured footprint, then reach underneath; guide only, not a collision certificate')
s.update(repair_start_frame=0,prepared_bilateral_approach=True,keypose_seed='Validated pickup, pull, lift, tabletop pose; release guide from original standing pose. Interpolation still requires full fitting/audit.')
write(dst/'manual_path_edits.json',s);write(dst/'keypose_receipt.json',dict(frames=times,trajectory_validated=False,source=str(src),seed_checks=seed_checks,seed_max_gap_m=.002))
print('CONNECTED_SEED_ONLY',times,flush=True)
