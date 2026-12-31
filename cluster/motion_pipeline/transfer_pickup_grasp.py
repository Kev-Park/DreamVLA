"""Transfer an object-relative grip from a measured complete pickup.

Only the grip hypothesis transfers: never the donor's task path or timing.
The receiving object geometry is used to refit physical finger contact. The
result is explicitly unvalidated until its own complete native replay passes.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest,object_frame_bounds

p=argparse.ArgumentParser(description=__doc__)
for k in ['probe','source-references','target-references','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--source-clip',required=True);p.add_argument('--target-clip',required=True)
p.add_argument('--profile',default='reference');p.add_argument('--time',type=float,required=True)
p.add_argument('--case-data');p.add_argument('--source-audit',type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
raw=json.loads((a.probe/'report.json').read_text());assert raw['complete']
assert not raw.get('prescribed_body_constraint_diagnostic'),'Body-constraint diagnostic is not a qualified native grip donor'
assert raw['object_pose_writes_after_initialization']==0 and not raw['artificial_support'] and not raw['disabled_colliders']
matches=[c for c in raw['cases'] if c['clip']==a.source_clip and (c['data']==a.case_data if a.case_data else c['profile']['label']==a.profile)]
assert len(matches)==1,'Choose an exact source trial';case=matches[0]
path=a.probe/case['data'];assert digest(path)==case['data_sha256']
audit=json.loads(a.source_audit.read_text());assert audit['complete'] and audit['raw_data_sha256']==digest(path)
metrics=audit['metrics']
# A load-bearing grip can seed a hypothesis even when its donor's release or
# unrelated hip clearance failed. Never inherit that donor as an accepted
# reference: the target still needs its own complete physical and visual gate.
carry_evidence=(metrics['actual_unsupported_fraction_during_reference_carry']>=.8 and
                metrics['carry_contact_fraction']>=.8 and metrics['carry_near_reference_fraction']>=.9 and
                metrics['carry_mean_object_error_m']<.05 and audit['reference_height_ratio_screen_passed'])
with np.load(path) as z:data={k:z[k].copy() for k in z.files}
i=int(np.argmin(abs(data['time']-a.time)));q=data['qpos'][i].copy();obj=data['object_pose_wxyz'][i].copy();names=data['joint_names'].tolist()
window=abs(data['time']-data['time'][i])<=.125
assert window.sum()>=40,'Select an interior measured grip segment'
if 'object_environment_contact_force' in data:
 unsupported=data['object_environment_contact_force'][:,2]<.1*float(next(c for c in json.loads((a.source_references/'manifest.json').read_text())['clips'] if c['clip']==a.source_clip)['mass_kg'])*9.81
else:
 masks=np.load(a.source_audit.parent/'support_contact_masks.npz');np.testing.assert_array_equal(masks['time'],data['time']);unsupported=~masks['actual_support']
parts=raw['robot_contact_filter_bodies'];force=np.linalg.norm(data['object_robot_force'],axis=-1)
source_manifest=json.loads((a.source_references/'manifest.json').read_text());source=next(c for c in source_manifest['clips'] if c['clip']==a.source_clip)
contact=np.ones(len(window),dtype=bool)
for side in source['active_hands']:
 ids=[j for j,n in enumerate(parts) if n.startswith(side+'_hand_') or n in [side+'_wrist_yaw_link',side+'_rubber_hand']]
 contact &= force[:,ids].sum(-1)>.1
error=np.linalg.norm(data['object_pose_wxyz'][:,:3]-data['reference_object'][:,:3],axis=-1)
segment_evidence=dict(first_time_s=float(data['time'][window][0]),last_time_s=float(data['time'][window][-1]),unsupported_fraction=float(unsupported[window].mean()),required_hand_contact_fraction=float(contact[window].mean()),mean_object_error_m=float(error[window].mean()),minimum_lift_m=float((data['object_pose_wxyz'][window,2]-data['object_pose_wxyz'][0,2]).min()))
local_load=(segment_evidence['unsupported_fraction']>=.9 and segment_evidence['required_hand_contact_fraction']>=.9 and segment_evidence['mean_object_error_m']<.05 and segment_evidence['minimum_lift_m']>.01)
assert audit['mechanical_screen_passed'] or carry_evidence or local_load,'No independently attributed load-bearing grip segment'
assert source['reference_sha256']==case['reference_sha256']
target_manifest=json.loads((a.target_references/'manifest.json').read_text());target=next(c for c in target_manifest['clips'] if c['clip']==a.target_clip)
assert source['active_hands']==target['active_hands'],'A different contact topology needs a new hypothesis'
source_model=RegisteredModel(a.source_references,source);source_model.pose(q,obj,names)
source_hand_depth=max([0.]+[h['depth_m'] for h in source_model.collisions() if h['category']=='object_robot' and any('_hand_' in b or b.endswith('_wrist_yaw_link') for b in h['bodies'])])
assert source_hand_depth<=.003,'The measured source grip contains excessive hand/object penetration; choose a safe loaded frame'
assert 'object_robot_force' in data,'Load-bearing contact transfer requires attributed full-body contact filters'
force_window=np.linalg.norm(data['object_robot_force'][max(0,i-10):i+11],axis=-1);parts=raw['robot_contact_filter_bodies'];contact_digits={};loads={}
for side in source['active_hands']:
 loads[side]={};contact_digits[side]=[]
 for digit in ['thumb','index','middle','palm']:
  ids=[j for j,n in enumerate(parts) if n.startswith(side+'_hand_'+digit+'_') or (digit=='palm' and n in [side+'_wrist_yaw_link',side+'_rubber_hand'])]
  load=float(np.median(force_window[:,ids].sum(-1))) if ids else 0.;loads[side][digit]=load
 for digit in ['thumb','index','middle','palm']:
  if loads[side][digit]>max(.1,.1*max(loads[side].values())) and source_model.gaps(source_model.hands[side][digit])['gap_m']<=.003:contact_digits[side].append(digit)
minimum_digits=1 if len(source['active_hands'])==2 else 2
assert all(len(v)>=minimum_digits for v in contact_digits.values()),'Donor frame lacks sufficient contact patches'
forces=np.linalg.norm(data['object_hand_force'][i],axis=-1)
assert all(forces[[j for j,n in enumerate(raw['contact_filter_bodies']) if n.startswith(s+'_')]].sum()>.1 for s in source['active_hands'])
model=RegisteredModel(a.target_references,target);clock,Q,O,n=model.load();assert n==names
frame=sum(target['contact_interval'])//2;new_obj=O[frame].copy()
source_bounds=object_frame_bounds(source_model,obj);source_center=source_bounds.mean(0)
model.pose(Q[frame],new_obj,names,collisions=False);target_bounds=object_frame_bounds(model,new_obj);target_center=target_bounds.mean(0)
rotation=Rotation.from_quat(new_obj[[4,5,6,3]])*Rotation.from_quat(obj[[4,5,6,3]]).inv()
source_anchor=obj[:3]+Rotation.from_quat(obj[[4,5,6,3]]).apply(source_center)
target_anchor=new_obj[:3]+Rotation.from_quat(new_obj[[4,5,6,3]]).apply(target_center)
from .measured_grasp_patches import extract as measured_patches
guides,guide_audit=measured_patches(source_model,data,i,names,parts,contact_digits,source_bounds,target_bounds)
q[:3]=target_anchor+rotation.apply(q[:3]-source_anchor);q[3:7]=(rotation*Rotation.from_quat(q[[4,5,6,3]])).as_quat()[[3,0,1,2]]
seed=q.copy();selected=[j for j,n in enumerate(names) if any(n.startswith(s+'_') for s in target['active_hands']) and any(k in n for k in ['shoulder','elbow','wrist','_hand_'])]
columns=7+np.array(selected);joints=np.array([model.m.joint(names[j]).id for j in selected]);low=np.maximum(model.m.jnt_range[joints,0],q[columns]-.25);high=np.minimum(model.m.jnt_range[joints,1],q[columns]+.25)
limits=raw['finger_target_limits_rad'];assert limits['names']==names[29:]
for k,j in enumerate(selected):
 if j>=29:
  low[k]=max(model.m.jnt_range[joints[k],0],limits['lower'][j-29]);high[k]=min(model.m.jnt_range[joints[k],1],limits['upper'][j-29])
retention=np.array([.15 if '_hand_' in names[j] else .4 for j in selected])
def residual(v):
 probe=q.copy();probe[columns]=v;model.pose(probe,new_obj,names,collisions=False);out=[]
 for side in target['active_hands']:
  for digit in ['thumb','index','middle','palm']:
   gap=model.gaps(model.hands[side][digit])['gap_m']
   out.append(300*min(0.,gap-.0001))
   if digit in contact_digits[side] and not any(g['side']==side and g['digit']==digit for g in guides):out.append(150*(gap-.0002))
 for guide in guides:
  b=model.m.body(guide['body']).id;B=model.R@model.d.xmat[b].reshape(3,3);point=model.R@model.d.xpos[b]+model.t+B@np.array(guide['hand_point_body'])
  O=Rotation.from_quat(new_obj[[4,5,6,3]]).as_matrix();normal=O@np.array(guide['normal_object']);want=new_obj[:3]+O@np.array(guide['object_point'])-.0002*normal
  W=2*np.eye(3)+100*np.outer(normal,normal)
  out.extend(W@(point-want));out.extend(2*(B@np.array(guide['normal_body'])-normal))
 return np.r_[out,retention*(v-seed[columns])]
fit=least_squares(residual,np.clip(q[columns],low+1e-9,high-1e-9),bounds=(low,high),max_nfev=100)
q[columns]=fit.x;model.pose(q,new_obj,names);gaps={s:{d:model.gaps(model.hands[s][d])['gap_m'] for d in ['thumb','index','middle','palm']} for s in target['active_hands']}
command=q[36:]+data['finger_target'][i]-data['qpos'][i,36:]
preload=command-q[36:];six=[]
for side,base in [('left',0),('right',7)]:
 for digit,cols in [('thumb',[base+1,base+2]),('index',[base+3,base+4]),('middle',[base+5,base+6])]:
  sign=(1. if digit=='thumb' else -1.)*(1. if side=='left' else -1.)
  six.append(float(np.clip(sign*preload[cols].mean(),-.24,.24)) if side in target['active_hands'] else 0.)
file=a.output/(a.target_clip+'_transferred_hypothesis.npz')
np.savez(file,time=np.arange(10)*.005,qpos=np.tile(q,(10,1)),object_pose_wxyz=np.tile(new_obj,(10,1)),finger_target=command,joint_names=np.array(names))
hand_geometry_valid=all(min(v.values())>=-.003 and sum(abs(g)<.003 for g in v.values())>=minimum_digits for v in gaps.values())
entry=dict(clip=a.target_clip,data=str(file.resolve()),data_sha256=digest(file),parameters=six+[0.,0.],required_contact_digits=contact_digits,unrepresented_opposition_preload_rad=[float(preload[0]),float(preload[7])],geometry=dict(valid=hand_geometry_valid,scope='Hand/object gaps only; not scene clearance or physical validation'),
          transferred_hypothesis=True,physically_validated_on_target=False,contact_gaps_m=gaps,native_contact_guides=guides,native_contact_guide_audit=guide_audit)
report=dict(complete=True,accepted=False,method=__doc__,cases=[entry],source_case=case,source_data_sha256=digest(path),source_frame=i,source_time_s=float(data['time'][i]),selected_load_segment=segment_evidence,donor_evidence_scope='Whole-motion mechanical screen passed' if audit['mechanical_screen_passed'] else ('Full near-reference carry hypothesis; donor clearance/release not approved' if carry_evidence else 'Local measured load-bearing segment only; complete donor motion failed'),
            source_manifest_sha256=digest(a.source_references/'manifest.json'),target_manifest_sha256=digest(a.target_references/'manifest.json'),contact_digits=contact_digits,
            source_mechanical_audit_sha256=digest(a.source_audit),source_mechanical_audit=str(a.source_audit.resolve()),source_mechanical_screen_passed=audit['mechanical_screen_passed'],source_scope='Measured load-bearing grip hypothesis only; no donor motion, release or clearance approval transfers',median_digit_load_N=loads,geometry_registration=dict(source_body_frame_bounds=source_bounds.tolist(),target_body_frame_bounds=target_bounds.tolist(),source_anchor_world=source_anchor.tolist(),target_anchor_world=target_anchor.tolist(),method='Match geometry centers in explicit object axes; body-frame origins need not agree'),controller_seed='Project measured command-minus-physical-state preload into existing six closure axes; opposition is already represented in the physical grip pose and is not added twice',finger_refit_evaluations=fit.nfev,training_gate_passed=False)
report['source_loaded_hand_penetration_m']=source_hand_depth
report['topology_basis']='Single-hand opposition needs at least two loaded digits; bimanual hooks may use one load-bearing digit on each hand. Digit count is not a force-closure certificate; target native retention/geometry and full pickup must still pass.'
(a.output/'report.json').write_text(json.dumps(report,indent=2));print('TRANSFERRED_GRIP_HYPOTHESIS',a.target_clip,gaps,flush=True)
