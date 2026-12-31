"""Audit a complete native trial, distinguishing carry from supported release.

This mechanical reconstruction audit is not trained-policy success scoring.
Passing numerical checks never substitutes for source-video review or unlocks
training. Body prescription and raw geometry limitations remain explicit.
"""
import argparse,json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['probe','references','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--clip',required=True);p.add_argument('--profile',default='reference');p.add_argument('--case-data',help='Exact raw-state filename for a search trial; required when labels repeat');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
raw=json.loads((a.probe/'report.json').read_text());assert raw['complete'] and raw['protocol']=='full_trajectory_dynamic_object_pickup_v1'
assert raw['object_pose_writes_after_initialization']==0 and not raw['artificial_support'] and not raw['disabled_colliders']
matches=[v for v in raw['cases'] if v['clip']==a.clip and (v['data']==a.case_data if a.case_data else v['profile']['label']==a.profile)]
assert len(matches)==1,'Select one exact trial with --case-data; labels may repeat across search rounds'
case=matches[0];path=a.probe/case['data'];assert digest(path)==case['data_sha256']
c=next(v for v in json.loads((a.references/'manifest.json').read_text())['clips'] if v['clip']==a.clip);assert case['reference_sha256']==c['reference_sha256']
model=RegisteredModel(a.references,c);clock,Q,O,names=model.load();model.pose(Q[0],O[0],names,collisions=False);A=Rotation.from_quat(O[0,[4,5,6,3]]).as_matrix();vertices=[]
for g in model.object_geoms:
 if model.m.geom_type[g]==mj.mjtGeom.mjGEOM_CYLINDER:
  angle=np.arange(128)*2*np.pi/128;radius,half=model.m.geom_size[g,:2]
  points=np.concatenate([np.c_[radius*np.cos(angle),radius*np.sin(angle),np.full(len(angle),z)] for z in [-half,half]])
  world=(points@model.d.geom_xmat[g].reshape(3,3).T+model.d.geom_xpos[g])@model.R.T+model.t
 else:world=model.vertices(g)
 vertices.append((world-O[0,:3])@A)
local=np.concatenate(vertices)
scene=json.loads((Path(model.scene).parent/'collision_scene_receipt.json').read_text());name=next(v['geom_name'] for v in scene['parametric_room_proxy_coverage'] if v['node']=='tabletop')
points=model.vertices(model.m.geom(name).id);center=points.mean(0);U,S,V=np.linalg.svd(points-center,full_matrices=False);axes=V.T;normal=axes[:,2]
if normal[2]<0:normal=-normal
top=float((points@normal).max());bounds=[((points-center)@axes[:,:2]).min(0),((points-center)@axes[:,:2]).max(0)]
def supported(poses):
 rotations=Rotation.from_quat(poses[:,[4,5,6,3]]).as_matrix();out=np.zeros(len(poses),dtype=bool)
 for start in range(0,len(poses),100):
  end=min(len(poses),start+100);v=np.einsum('tij,nj->tni',rotations[start:end],local)+poses[start:end,None,:3]
  floor=v[:,:,2].min(1)<=.003;xy=(v-center)@axes[:,:2];height=v@normal-top
  within=np.all((xy>=np.array(bounds[0])-.002)&(xy<=np.array(bounds[1])+.002),axis=-1)
  table=(within&(abs(height)<=.003)).any(1);out[start:end]=floor|table
 return out
with np.load(path) as z:data={k:z[k].copy() for k in z.files}
time=data['time'];expected=data['reference_object'];actual=data['object_pose_wxyz'];lift=expected[:,2]-expected[0,2]
reference_support=supported(expected);geometry_support=supported(actual);actual_support=geometry_support.copy();carry=(lift>.01)&~reference_support
support_measurement='Geometric proximity only; native environment-force residual unavailable in this legacy trace'
if 'object_environment_contact_force' in data:
 # Geometry alone can label a bottle near a table edge as supported even when
 # that edge carries no weight. Use measured total contact minus every robot
 # contact filter to attribute native room/floor load, and retain both reports.
 threshold=.1*float(c['mass_kg'])*9.81
 actual_support=data['object_environment_contact_force'][:,2]>threshold
 support_measurement='Native upward environment load > 10% object weight; total object contact force minus all robot-body filtered forces. Geometry reported separately.'
force=np.linalg.norm(data['object_hand_force'],axis=-1);parts=raw['contact_filter_bodies'];contact=np.ones(len(time),dtype=bool)
for side in c['active_hands']:contact &=force[:,[j for j,n in enumerate(parts) if n.startswith(side+'_')]].sum(-1)>.1
error=np.linalg.norm(actual[:,:3]-expected[:,:3],axis=1);angle=2*np.arccos(np.clip(abs((actual[:,3:]*expected[:,3:]).sum(-1)),0.,1.))
tail=time>=max(c['last_timestamp_s']+.3,float(time[-1])-.4);assert tail.sum()>3
position_speed=np.linalg.norm(np.diff(actual[:,:3],axis=0)/np.diff(time)[:,None],axis=-1)
rotations=Rotation.from_quat(actual[:,[4,5,6,3]])
angular_speed=(rotations[:-1].inv()*rotations[1:]).magnitude()/np.diff(time)
tail_edges=tail[:-1]&tail[1:]
position_range=float(np.linalg.norm(actual[tail,:3]-actual[np.flatnonzero(tail)[0],:3],axis=-1).max())
target_rest=bool(reference_support[-1]);stable=bool(position_speed[tail_edges].max()<.05 and angular_speed[tail_edges].max()<.25 and position_range<.01)
endpoint=bool(actual_support[tail].mean()>.9) if target_rest else bool(contact[tail].mean()>.8)
geometry=[]
for i in range(len(time)):
 model.pose(data['qpos'][i],actual[i],names)
 for hit in model.collisions():geometry.append(dict(time_s=float(time[i]),**hit))
def intended_grasp(v):return v['category']=='object_robot' and any(any(b.startswith(s+'_hand_') or b in [s+'_wrist_yaw_link',s+'_rubber_hand'] for s in c['active_hands']) for b in v['bodies'])
unwanted=[v for v in geometry if not intended_grasp(v) and v['category']!='object_room' and not (v['category']=='robot_room' and any('ankle' in b for b in v['bodies']))]
metrics=dict(maximum_object_lift_m=float(actual[:,2].max()-actual[0,2]),reference_lift_m=float(lift.max()),
 unsupported_carry_samples=int(carry.sum()),carry_contact_fraction=float(contact[carry].mean()) if carry.any() else 0.,
 carry_mean_object_error_m=float(error[carry].mean()) if carry.any() else None,carry_max_object_error_m=float(error[carry].max()) if carry.any() else None,
 carry_near_reference_fraction=float((error[carry]<.05).mean()) if carry.any() else 0.,carry_mean_orientation_error_rad=float(angle[carry].mean()) if carry.any() else None,
 final_position_error_m=float(error[-1]),final_orientation_error_rad=float(angle[-1]),expected_supported_finish=target_rest,actual_supported_finish_fraction=float(actual_support[tail].mean()),
 endpoint_mechanism_satisfied=endpoint,endpoint_stable=stable,tail_max_speed_m_s=float(np.linalg.norm(data['object_velocity'][tail,:3],axis=-1).max()),
 tail_position_derived_max_speed_m_s=float(position_speed[tail_edges].max()),tail_orientation_derived_max_speed_rad_s=float(angular_speed[tail_edges].max()),tail_position_range_m=position_range,
 actual_unsupported_fraction_during_reference_carry=float((~actual_support[carry]).mean()) if carry.any() else 0.,
 geometry_supported_fraction_during_reference_carry=float(geometry_support[carry].mean()) if carry.any() else 0.,
 actual_support_measurement=support_measurement,
 maximum_finger_torque_Nm=float(abs(data['finger_torque']).max()),
 maximum_unwanted_penetration_m=max([0.]+[v['depth_m'] for v in unwanted]),
 maximum_hand_object_penetration_m=max([0.]+[v['depth_m'] for v in geometry if intended_grasp(v)]),
 geometry_worst=sorted(geometry,key=lambda v:v['depth_m'],reverse=True)[:15])
metrics['unwanted_geometry_worst']=sorted(unwanted,key=lambda v:v['depth_m'],reverse=True)[:10]
if 'native_contact_min_separation' in data:
 depth=np.maximum(0.,-data['native_contact_min_separation']);order=np.argsort(depth.ravel())[-8:][::-1]
 metrics['maximum_native_robot_contact_penetration_m']=float(depth.max())
 metrics['native_contact_separation_worst']=[dict(time_s=float(time[i]),body=raw['robot_contact_filter_bodies'][j],depth_m=float(depth[i,j])) for i,j in [np.unravel_index(k,depth.shape) for k in order]]
 metrics['native_contact_separation_scope']=raw['native_contact_separation_scope']
 hand=np.array([any(n.startswith(s+'_hand_') or n in [s+'_wrist_yaw_link',s+'_rubber_hand'] for s in c['active_hands']) for n in raw['robot_contact_filter_bodies']])
 metrics['maximum_native_hand_object_penetration_m']=float(depth[:,hand].max(initial=0.))
 metrics['maximum_native_nonhand_object_penetration_m']=float(depth[:,~hand].max(initial=0.))
native_screen=bool('native_contact_min_separation' in data and metrics['maximum_native_hand_object_penetration_m']<.003 and metrics['maximum_native_nonhand_object_penetration_m']<.001)
metrics['native_contact_check_available']='native_contact_min_separation' in data
height_screen=bool(metrics['maximum_object_lift_m']>=.8*metrics['reference_lift_m'])
task_screen=bool(carry.any() and metrics['actual_unsupported_fraction_during_reference_carry']>=.9 and metrics['carry_contact_fraction']>=.8 and metrics['carry_near_reference_fraction']>=.8 and metrics['final_position_error_m']<.05 and endpoint and stable)
screen=task_screen and metrics['maximum_unwanted_penetration_m']<.001 and metrics['maximum_hand_object_penetration_m']<.003 and native_screen
result=dict(complete=True,task_motion_screen_passed=task_screen,mechanical_screen_passed=screen,reference_height_ratio_screen_passed=height_screen,visual_review_complete=False,training_gate_passed=False,clip=a.clip,profile=case['profile']['label'],case_data=case['data'],search_iteration=case.get('search_iteration',0),
 diagnostic_reference_playback_rate=case['profile'].get('playback_rate',1.),probe_modified_reference_files=False,geometry_sample_rate_hz=1/float(np.median(np.diff(time))),native_contact_limit_screen_passed=native_screen,
 protocol='v2: actual unsupported transport, required-hand contact, reference position fidelity, supported/held endpoint and observed-pose terminal stability. Peak-height ratio is reported separately: a tilted resting object can gain center height without a pickup.',metrics=metrics,
 raw_report_sha256=digest(a.probe/'report.json'),raw_data_sha256=digest(path),reference_manifest_sha256=digest(a.references/'manifest.json'),
 limitations=['Root/body externally prescribed; no free-body balance certificate.','Support from reference/recorded geometry is distinct from measured hand forces.','Native reported velocity and pose-derived velocity are both reported: prescribed-articulation contact can show a velocity/transform discrepancy. Inspect both; terminal stability uses observed transforms.','Reference/original display meshes may differ from native cooked shapes; inspect discrepancy before promotion.','A numerical screen cannot establish source-video task fidelity or unlock training.'])
(a.output/'report.json').write_text(json.dumps(result,indent=2));np.savez(a.output/'support_contact_masks.npz',time=time,reference_support=reference_support,actual_support=actual_support,unsupported_carry=carry,required_hand_contact=contact,object_error_m=error)
print('PICKUP_TRIAL_AUDIT',a.clip,screen,metrics,flush=True)
