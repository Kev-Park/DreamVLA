"""Attribute a native finger-tracking-error scenario to its exact motion parent."""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest
from .pickup_control_search import cost

p=argparse.ArgumentParser(description=__doc__)
for k in ['probe','references','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--clip',required=True);p.add_argument('--profile');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
raw=json.loads((a.probe/'report.json').read_text());assert raw['complete'];manifest=json.loads((a.references/'manifest.json').read_text());c=next(v for v in manifest['clips'] if v['clip']==a.clip)
cases=[v for v in raw['cases'] if v['clip']==a.clip];case=next(v for v in cases if v['profile']['label']==a.profile) if a.profile else min(cases,key=cost)
file=a.probe/case['data'];assert digest(file)==case['data_sha256'] and c['reference_sha256']==case['reference_sha256']
with np.load(file) as z:data={k:z[k].copy() for k in z.files}
ref=a.references/c['reference'];assert digest(ref)==c['reference_sha256']
with np.load(ref) as z:
 names=z['finger_joint_names'].copy();expected=np.stack([np.interp(data['time'],z['time'],z['finger_joint_positions'][:,j]) for j in range(14)],axis=-1)
np.testing.assert_array_equal(data['joint_names'][-14:],names)
scenario=a.output/'tracking_scenario.npz';np.savez(scenario,time=data['time'],finger_error=data['qpos'][:,36:]-expected,finger_names=names)
grasp_frame=c['contact_interval'][0]
if c.get('grasp_motion_targets'):
 metadata=json.loads(Path(c['grasp_motion_targets']['metadata']).read_text());grasp_frame=metadata['grasp_frame']
spec=dict(path=str(scenario.resolve()),sha256=digest(scenario),source_reference=str(ref.resolve()),source_reference_sha256=digest(ref),source_data=str(file.resolve()),source_data_sha256=digest(file),source_report_sha256=digest(a.probe/'report.json'),source_profile=case['profile'],object_guard_until_s=grasp_frame/30,scope='Robot/room, robot/self and pre-acquisition object clearance; local prediction requiring a new native replay',maximum_measured_joint_error_rad=float(abs(data['qpos'][:,36:]-expected).max()))
refs=a.output/'references';refs.mkdir();new=copy.deepcopy(manifest)
for v in new['clips']:
 (refs/v['reference']).symlink_to((a.references/v['reference']).resolve())
 if v['clip']==a.clip:v['native_tracking_clearance']=spec
(refs/'manifest.json').write_text(json.dumps(new,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,method=__doc__,scenario=spec),indent=2));print('NATIVE_TRACKING_SCENARIO',a.clip,case['profile']['label'],flush=True)
