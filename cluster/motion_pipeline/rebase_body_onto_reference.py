"""Combine an attributed body repair with corrected finger references.

Require identical time, independent object trajectory, embodiment and native
scene assets. Copy only root/body arrays; keep the new finger/reference clock
fields. Reuse the exact diagnostic hand profiles explicitly, and require fresh
native validation of the combined result. Never inherit an acceptance result.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['reference-candidate','body-candidate','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--clip',required=True);a=p.parse_args();b=json.loads((a.reference_candidate/'bundle.json').read_text());body=json.loads((a.body_candidate/'bundle.json').read_text());refs=Path(b['reference_dir']);bodyrefs=Path(body['reference_dir']);m=json.loads((refs/'manifest.json').read_text());bm=json.loads((bodyrefs/'manifest.json').read_text())
c=next(v for v in m['clips'] if v['clip']==a.clip);bc=next(v for v in bm['clips'] if v['clip']==a.clip);assert c['kinematic_calibration']==bc['kinematic_calibration']
for field in ['object','room']:
    x=next(v for v in b['clips'] if v['clip']==a.clip)[field];y=next(v for v in body['clips'] if v['clip']==a.clip)[field];assert digest(x)==digest(y)
f=refs/c['reference'];bf=bodyrefs/bc['reference'];assert digest(f)==c['reference_sha256'] and digest(bf)==bc['reference_sha256']
with np.load(f) as z:data={k:z[k].copy() for k in z.files}
with np.load(bf) as z:
    for field in ['time','object_pose_wxyz','body_joint_names','finger_joint_names']:np.testing.assert_array_equal(data[field],z[field])
    data['root_pose_wxyz']=z['root_pose_wxyz'].copy();data['body_joint_positions']=z['body_joint_positions'].copy()
a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';outrefs.mkdir();new=copy.deepcopy(m)
evidence=dict(method=__doc__,reference_source=str(f.resolve()),reference_source_sha256=digest(f),body_source=str(bf.resolve()),body_source_sha256=digest(bf),body_candidate_report_sha256=digest(a.body_candidate/'report.json'),native_assets_unchanged=True,object_and_clock_bitwise_fixed=True,finger_fields_copied_from_reference_candidate=True,requires_fresh_native_replay=True)
for v in new['clips']:
    target=outrefs/v['reference']
    if v['clip']!=a.clip:target.symlink_to((refs/v['reference']).resolve());continue
    np.savez(target,**data);v.update(reference_sha256=digest(target),body_reference_rebase=evidence)
    if bc.get('supported_carry_revision'):v['supported_carry_revision']=bc['supported_carry_revision']
(outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve());b['pickup_probe']['profiles']=copy.deepcopy(body['pickup_probe']['profiles']);b['pickup_probe']['profile_rebase_source_sha256']=digest(a.body_candidate/'bundle.json')
(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,executable=False,training_gate_passed=False,body_reference_rebase=evidence),indent=2));print('BODY_REFERENCE_REBASE',a.clip)
