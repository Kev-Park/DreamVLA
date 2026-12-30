"""Calibrate initial prop support from contact-free native settling evidence.

No grasp outcome is used. Preserve source timing and apply one constant object-
frame calibration throughout the track, rather than returning to a tilted prior.
This constructs an unpromoted reference candidate, not a pickup certificate.
"""
import argparse,copy,json,subprocess,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest
from .stance_lock import audit

p=argparse.ArgumentParser(description=__doc__)
for k in ['assets','probe','output']:p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);refs=a.output/'references';states=a.output/'states';refs.mkdir();states.mkdir()
assets=json.loads(a.assets.read_text());original=Path(assets['reference_dir']);manifest=json.loads((original/'manifest.json').read_text());new=copy.deepcopy(manifest)
raw=json.loads((a.probe/'report.json').read_text());assert raw['complete'] and not raw['artificial_support'] and not raw['disabled_colliders']
assert raw['reference_manifest_sha256']==digest(original/'manifest.json')
report=dict(complete=False,accepted=False,method=__doc__,source_probe_sha256=digest(a.probe/'report.json'),source_assets_sha256=digest(a.assets),
    clips=[],revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),training_started=False,started=time.time())
review=dict(complete=True,cases=[],policy_evaluated=False,training_gate_passed=False)
for c in new['clips']:
 case=next(v for v in raw['cases'] if v['clip']==c['clip'] and v['profile']['label']=='reference');path=a.probe/case['data'];assert digest(path)==case['data_sha256']
 source=next(v for v in assets['clips'] if v['clip']==c['clip']);assert case['object_asset_sha256']==digest(source['object']) and case['room_asset_sha256']==digest(source['room'])
 with np.load(path) as z:
  window=(z['time']>=.9)&(z['time']<=1.3);assert window.sum()>10
  force=float(np.linalg.norm(z['object_hand_force'][window],axis=-1).max());assert force<.01,(c['clip'],'Robot contact contaminates support calibration',force)
  velocity=float(np.linalg.norm(z['object_velocity'][window,:3],axis=-1).max());assert velocity<.02,(c['clip'],'Prop has not settled',velocity)
  stationary=z['reference_object'][window];assert np.max(np.linalg.norm(stationary[:,:3]-stationary[0,:3],axis=-1))<.003
  pose=z['object_pose_wxyz'][window];rest=np.median(pose[:,:3],axis=0);rest_rotation=Rotation.from_quat(pose[:,[4,5,6,3]]).mean()
 model=RegisteredModel(original,c);clock,Q,O,names=model.load();offset=rest-O[0,:3];C=rest_rotation*Rotation.from_quat(O[0,[4,5,6,3]]).inv()
 assert np.linalg.norm(offset)<.03 and C.magnitude()<.15,(c['clip'],'Support adjustment exceeds small-calibration bounds')
 original_rotations=Rotation.from_quat(O[:,[4,5,6,3]]);local_offset=original_rotations[0].inv().apply(offset)
 local_rotation=original_rotations[0].inv()*rest_rotation
 corrected=O.copy();corrected[:,:3]+=original_rotations.apply(np.tile(local_offset,(len(O),1)))
 rotations=original_rotations*local_rotation
 corrected[:,3:]=rotations.as_quat()[:,[3,0,1,2]]
 with np.load(original/c['reference']) as z:data={k:z[k].copy() for k in z.files}
 data['object_pose_wxyz']=corrected;target=refs/c['reference'];np.savez(target,**data)
 provenance=dict(source_data=str(path),source_data_sha256=digest(path),window_s=[.9,1.3],maximum_robot_hand_contact_N=force,maximum_rest_speed_m_s=velocity,
   translation_world_m=offset.tolist(),rotation_world_rotvec_rad=C.as_rotvec().tolist(),maximum_rotation_rad=float(C.magnitude()),
   application='Constant object-frame correction for all timestamps; preserves estimated motion and removes the same rest-pose bias throughout.',independent_of_robot_grasp=True)
 c.update(reference_sha256=digest(target),support_calibration=provenance,object_reference_parent_sha256=manifest['clips'][new['clips'].index(c)]['reference_sha256'])
 metrics={}
 for label,obj in [('parent',O),('candidate',corrected)]:
  metrics[label]=audit(model,clock,Q,obj,names,True);file=states/(c['clip']+'_'+label+'.npz')
  np.savez(file,time=clock,qpos=Q,object_pose_wxyz=obj,joint_names=np.array(names))
  review['cases'].append(dict(clip=c['clip'],label=label,motion=int(c['clip'][-2:]),data=file.name,data_sha256=digest(file),frames=len(clock),duration_s=float(clock[-1]),termination=['reference_end; object support calibration only'],kinematic_calibration=c['kinematic_calibration'],review_note='Support calibration; scripted reference preview, not pickup'))
 report['clips'].append(dict(clip=c['clip'],provenance=provenance,metrics=metrics));(a.output/'report.json').write_text(json.dumps(report,indent=2));print('OBJECT_SUPPORT_CALIBRATION',c['clip'],provenance,flush=True)
new.update(parent_manifest_sha256=digest(original/'manifest.json'),status='independent_support_calibration_candidate_pending_review',training_started=False)
(refs/'manifest.json').write_text(json.dumps(new,indent=2));(states/'report.json').write_text(json.dumps(review,indent=2))
bundle=copy.deepcopy(assets);bundle['reference_dir']=str(refs.resolve());bundle['support_calibration_report']=str((a.output/'report.json').resolve());(a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
report.update(complete=True,finished=time.time());(a.output/'report.json').write_text(json.dumps(report,indent=2))
