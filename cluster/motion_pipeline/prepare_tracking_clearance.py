"""Attribute a native finger-tracking-error scenario to its exact motion parent."""
import argparse,copy,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .reference_diagnostics import digest
from .pickup_control_search import cost

p=argparse.ArgumentParser(description=__doc__)
for k in ['probe','references','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--clip',required=True);p.add_argument('--profile');p.add_argument('--case-data');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
raw=json.loads((a.probe/'report.json').read_text());assert raw['complete'];manifest=json.loads((a.references/'manifest.json').read_text());c=next(v for v in manifest['clips'] if v['clip']==a.clip)
cases=[v for v in raw['cases'] if v['clip']==a.clip]
if a.case_data or a.profile:
 selected=[v for v in cases if (v['data']==a.case_data if a.case_data else v['profile']['label']==a.profile)];assert len(selected)==1,'Select one exact case';case=selected[0]
else:case=min(cases,key=cost)
assert case['profile'].get('playback_rate',1.)==1.,'Materialize a changed reference clock before fitting a tracking scenario'
file=a.probe/case['data'];assert digest(file)==case['data_sha256'] and c['reference_sha256']==case['reference_sha256']
with np.load(file) as z:data={k:z[k].copy() for k in z.files}
ref=a.references/c['reference'];assert digest(ref)==c['reference_sha256']
with np.load(ref) as z:
 names=z['finger_joint_names'].copy();expected=np.stack([np.interp(data['time'],z['time'],z['finger_joint_positions'][:,j]) for j in range(14)],axis=-1)
np.testing.assert_array_equal(data['joint_names'][-14:],names)
values=dict(time=data['time'],finger_error=data['qpos'][:,36:]-expected,finger_names=names)
# Nearby complete carries supply correlated object-error scenarios. Never
# extrapolate a dropped object's path into a new reference or avoidance target.
object_guard=False
if ('reference_object' in data and case['maximum_object_lift_m']>=.8*case['reference_lift_m'] and
    case['mean_error_during_lift_m'] is not None and case['mean_error_during_lift_m']<.05 and case['final_object_error_m']<.05):
 error=data['object_pose_wxyz'][:,:3]-data['reference_object'][:,:3]
 if np.linalg.norm(error,axis=1).max()<.06:
  delta=Rotation.from_quat(data['object_pose_wxyz'][:,[4,5,6,3]])*Rotation.from_quat(data['reference_object'][:,[4,5,6,3]]).inv()
  values.update(object_position_error_world=error,object_rotation_error_wxyz=delta.as_quat()[:,[3,0,1,2]]);object_guard=True
scenario=a.output/'tracking_scenario.npz';np.savez(scenario,**values)
grasp_frame=c['contact_interval'][0]
if c.get('grasp_motion_targets'):
 metadata=json.loads(Path(c['grasp_motion_targets']['metadata']).read_text());grasp_frame=metadata['grasp_frame']
spec=dict(path=str(scenario.resolve()),sha256=digest(scenario),source_reference=str(ref.resolve()),source_reference_sha256=digest(ref),source_data=str(file.resolve()),source_data_sha256=digest(file),source_report_sha256=digest(a.probe/'report.json'),source_profile=case['profile'],object_guard_until_s=grasp_frame/30,scope='Robot/room, robot/self and pre-acquisition object clearance; local prediction requiring a new native replay',maximum_measured_joint_error_rad=float(abs(data['qpos'][:,36:]-expected).max()))
spec.update(correlated_object_body_guard=object_guard,reference_object_track_changed=False)
release=c.get('contact_release_evidence')
if release:spec['object_guard_after_s']=release['finger_opening_interval_frames'][1]/30
if object_guard:spec['scope']+='; correlated measured object error also guards non-grasp body clearance throughout'
refs=a.output/'references';refs.mkdir();new=copy.deepcopy(manifest)
for v in new['clips']:
 (refs/v['reference']).symlink_to((a.references/v['reference']).resolve())
 if v['clip']==a.clip:v['native_tracking_clearance']=spec
(refs/'manifest.json').write_text(json.dumps(new,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,method=__doc__,scenario=spec),indent=2));print('NATIVE_TRACKING_SCENARIO',a.clip,case['profile']['label'],flush=True)
