"""Retain a safe contact anchor and remove unsupported hand reconfiguration.

Preserve body, object, clock, inactive hand and all pre-edit poses. Reference
finger reference comes from the same reference interval; the wrist/object
relation comes from the freely simulated loaded grasp. This can correct a
persistent object-tracking offset by changing the robot, never the object track.
Physical joint states are not confused with virtual motor targets. This produces
an unapproved candidate requiring geometry, paired video and fresh physics.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import RegisteredModel,digest
from .stance_lock import audit

p=argparse.ArgumentParser(description=__doc__)
for k in ['probe','worker','source-audit','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--case-data',required=True);p.add_argument('--clip',required=True)
p.add_argument('--hold-time',type=float,required=True);p.add_argument('--edit-time',type=float,required=True)
a=p.parse_args();raw=json.loads((a.probe/'report.json').read_text());assert raw['complete']
case=next(c for c in raw['cases'] if c['clip']==a.clip and c['data']==a.case_data)
assert digest(a.probe/case['data'])==case['data_sha256']
source_audit=json.loads(a.source_audit.read_text());assert source_audit['complete'] and source_audit['raw_data_sha256']==case['data_sha256']
assert json.loads((a.worker/'report.json').read_text())['complete']
profile=case['profile'];assert not profile.get('diagnostic_preload_scale',0.) and not any(profile['parameters'][6:]) and profile.get('playback_rate',1.)==1.
bundle_path=Path(raw['assets_path']);assert digest(bundle_path)==raw['assets_sha256'];bundle=json.loads(bundle_path.read_text());refs=Path(bundle['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());c=next(c for c in manifest['clips'] if c['clip']==a.clip);assert c['reference_sha256']==case['reference_sha256']
model=RegisteredModel(refs,c);clock,Q,O,names=model.load();source=a.worker/'states'/(a.clip+'_candidate.npz')
with np.load(source) as z:
 for k,v in [('time',clock),('qpos',Q),('object_pose_wxyz',O),('joint_names',names)]:np.testing.assert_array_equal(z[k],v)
with np.load(a.probe/case['data']) as z:
 window=abs(z['time']-a.hold_time)<.1
 assert window.sum()>20
 with np.load(a.source_audit.parent/'support_contact_masks.npz') as masks:
  np.testing.assert_array_equal(masks['time'],z['time'])
  unsupported_fraction=float((~masks['actual_support'][window]).mean())
  anchor=int(np.argmin(abs(z['time']-a.hold_time)))
  contact_fraction=float(masks['required_hand_contact'][window].mean())
  assert contact_fraction>.9 if unsupported_fraction>.9 else bool(masks['required_hand_contact'][anchor])
  anchor_scope='Measured unsupported loaded grip' if unsupported_fraction>.9 else 'Measured supported acquisition hypothesis; no load-bearing or pickup approval'
 assert float(np.linalg.norm(z['object_pose_wxyz'][window,:3]-z['reference_object'][window,:3],axis=1).mean())<.05
 force=np.linalg.norm(z['object_robot_force'][window],axis=-1)
 for side in c['active_hands']:
  ids=[j for j,n in enumerate(raw['robot_contact_filter_bodies']) if n.startswith(side+'_hand_')]
  if unsupported_fraction>.9:assert (force[:,ids].sum(-1)>.1).mean()>.9
  else:
   at=int(np.argmin(abs(z['time'][window]-a.hold_time)));assert force[at,ids].sum()>.1
 anchor=int(np.argmin(abs(z['time']-a.hold_time)))
 measured_q=z['qpos'][anchor].copy();measured_object=z['object_pose_wxyz'][anchor].copy()
 measured_object_error=(measured_object[:3]-z['reference_object'][anchor,:3]).tolist()
selected=np.array([j for j,n in enumerate(names[29:]) if any(n.startswith(s+'_') for s in c['active_hands'])]);first=int(np.searchsorted(clock,a.edit_time));last=c.get('contact_release_evidence',{}).get('finger_opening_interval_frames',[len(Q)-1])[0]
assert first<last
anchor_reference=int(np.argmin(abs(clock-a.hold_time)))
pose=Q[anchor_reference,36:][selected].copy()
model.pose(measured_q,measured_object,names,collisions=False)
depth=max([0.]+[h['depth_m'] for h in model.collisions() if h['category']=='object_robot' and any('hand_' in b or 'wrist' in b for b in h['bodies'])])
assert depth<=.003,'The selected loaded anchor is interpenetrating; choose a safe observed grip'
from scipy.spatial.transform import Rotation
object_basis=Rotation.from_quat(measured_object[[4,5,6,3]]).as_matrix();relative={}
for side in c['active_hands']:
 b=model.m.body(side+'_wrist_yaw_link').id;p=model.R@model.d.xpos[b]+model.t;B=model.R@model.d.xmat[b].reshape(3,3)
 relative[side]=dict(position_object=(object_basis.T@(p-measured_object[:3])).tolist(),rotation_object=(object_basis.T@B).tolist())
transition=max(1/30,a.hold_time-clock[first]) if a.hold_time>=clock[first] else .3
candidate=Q.copy();u=np.clip((clock[first:last+1]-clock[first])/transition,0,1);u=u*u*u*(10+u*(-15+6*u))
candidate[np.ix_(np.arange(first,last+1),36+selected)]=(1-u[:,None])*Q[first:last+1,36:][:,selected]+u[:,None]*pose
release=c.get('contact_release_evidence')
if release:
 opening,depart=release['finger_opening_interval_frames']
 assert last==opening
 # Join the retained loaded posture to the existing opening trajectory,
 # preserving its timing and neutral endpoint instead of jumping back to the
 # old loaded hand on the first opening frame.
 v=np.clip((clock[opening:]-clock[opening])/max(clock[depart]-clock[opening],1e-9),0.,1.);v=v*v*v*(10+v*(-15+6*v))
 candidate[np.ix_(np.arange(opening,len(Q)),36+selected)]=Q[opening:,36:][:,selected]+(1-v[:,None])*(candidate[opening,36+selected]-Q[opening,36+selected])
np.testing.assert_array_equal(candidate[:,:36],Q[:,:36]);np.testing.assert_array_equal(candidate[:first],Q[:first])
a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';states=a.output/'states';outrefs.mkdir();states.mkdir();new=copy.deepcopy(manifest);metrics={}
for label,T in [('parent',Q),('candidate',candidate)]:
 metrics[label]=audit(model,clock,T,O,names,True);np.savez(states/(a.clip+'_'+label+'.npz'),time=clock,qpos=T,object_pose_wxyz=O,joint_names=np.array(names))
for meta in new['clips']:
 file=outrefs/meta['reference']
 if meta['clip']!=a.clip:file.symlink_to((refs/meta['reference']).resolve());continue
 with np.load(refs/meta['reference']) as z:arrays={k:z[k].copy() for k in z.files}
 arrays['finger_joint_positions']=candidate[:,36:];np.savez(file,**arrays);meta['reference_sha256']=digest(file)
 meta['motion_revision_interval_frames']=[first,len(Q)-1 if release else last]
 meta['grasp_posture_lock']=dict(joint_names=[names[29+j] for j in selected],interval_frames=[first,last],object_relative_wrist=relative,transition_duration_s=transition,evidence=dict(raw_case=a.case_data,raw_data_sha256=digest(a.probe/a.case_data),hold_time_s=a.hold_time,anchor_scope=anchor_scope,source_window_unsupported_fraction=unsupported_fraction,anchor_hand_object_penetration_m=depth,reference_finger_anchor_frame=anchor_reference,measured_object_error_world_m=measured_object_error,relation_basis='Native loaded wrist relative to native freely simulated object; reference fingers remain separate from motor commands',reason='Preserve a demonstrated safe contact posture, and correct its tracking offset through robot motion rather than moving the independent object reference. A supported anchor remains an unvalidated acquisition hypothesis.'))
 if 'native_tracking_clearance' in meta:meta.setdefault('superseded_tracking_scenarios',[]).append(meta.pop('native_tracking_clearance'))
new.update(status='Stabilized loaded grasp; pending geometry/video/native pickup validation',training_started=False)
(outrefs/'manifest.json').write_text(json.dumps(new,indent=2));bundle['reference_dir']=str(outrefs.resolve());(a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
report=dict(complete=True,accepted=False,executable=False,comparison_parent='initialization candidate',calibration=c['kinematic_calibration'],initialization=dict(path=str(source.resolve()),sha256=digest(source)),optimization_joint_names=[names[29+j] for j in selected],clips=[dict(clip=a.clip,metrics=metrics)],method=__doc__,training_gate_passed=False)
(a.output/'report.json').write_text(json.dumps(report,indent=2));print('LOADED_GRASP_STABILIZED',a.clip,metrics['candidate']['collision_240hz']['maximum_depth_m'])
