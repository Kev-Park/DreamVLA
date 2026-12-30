"""Propose bounded virtual targets around a measured settled finger posture.

Remove excess position overdrive beyond the native effort-saturation range.
The physical pose, native PD law, gains, effort limits, object and scene stay
unchanged. The conditioned targets are an untested hypothesis requiring a new
native retention screen and complete pickup. Do not inherit donor acceptance.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['assets','search','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--source-clip',required=True);p.add_argument('--target-clip',required=True);a=p.parse_args()
b=json.loads(a.assets.read_text());rp=a.search/'report.json';report=json.loads(rp.read_text());assert report['complete']
case=next(c for c in report['cases'] if c['clip']==a.source_clip);f=a.search/case['data'];assert digest(f)==case['data_sha256']
with np.load(f) as z:physical=np.median(z['qpos'][-10:,36:],axis=0);command=z['finger_target'].copy()
g=report['finger_dof_properties'];kp=np.asarray(g['joint_stiffness']);effort=np.asarray(g['joint_effort_limits']);assert (kp>0).all() and (effort>0).all()
np.testing.assert_allclose(kp,np.tile(kp[0],(len(kp),1)));np.testing.assert_allclose(effort,np.tile(effort[0],(len(effort),1)))
bound=1.25*effort[0]/kp[0];offset=command-physical;conditioned=physical+np.clip(offset,-bound,bound)
# At zero joint velocity both commands produce the same saturated torque at
# the measured posture. That local identity is not a retention guarantee.
np.testing.assert_allclose(np.clip(kp[0]*(conditioned-physical),-effort[0],effort[0]),np.clip(kp[0]*offset,-effort[0],effort[0]),atol=1e-6)
evidence=dict(method=__doc__,source_report_sha256=digest(rp),source_case_sha256=digest(f),native_saturation_offset_rad=(effort[0]/kp[0]).tolist(),conditioned_bound_rad=bound.tolist(),original_command_offset_rad=offset.tolist(),conditioned_command_offset_rad=(conditioned-physical).tolist(),original_motor_target=command.tolist(),proposed_motor_target=conditioned.tolist(),native_properties_unchanged=True,full_pickup_validated=False)
b.setdefault('grasp_motor_reference_overrides',{})[a.target_clip]=conditioned.tolist()
b['motor_target_conditioning']=evidence;b.pop('grasp_search_geometry',None)
b['grasp_control_proposals']=[dict(clip=c['clip'],parameters=[0.]*8) for c in json.loads((Path(b['reference_dir'])/'manifest.json').read_text())['clips']]
a.output.mkdir(parents=True,exist_ok=False);(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,motor_target_conditioning=evidence),indent=2));print('CONDITIONED_GRASP_MOTOR',a.target_clip,evidence,flush=True)
