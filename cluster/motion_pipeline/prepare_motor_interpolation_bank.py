"""Separate geometric body corrections from uncertain motor inverse estimates.

The candidate body/root/object/scene are fixed. Prepare coarse and small-step
convex motor-reference mixtures through the existing reference-bank diagnostic.
No gain, limit, policy action or physics change. Materialization and a new
zero-residual replay remain mandatory before any qualification.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
from .reference_diagnostics import digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['candidate','baseline','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--clip',required=True);a=p.parse_args()
    b=json.loads((a.candidate/'bundle.json').read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text())
    bb=json.loads((a.baseline/'bundle.json').read_text());old_refs=Path(bb['reference_dir']);old_manifest=json.loads((old_refs/'manifest.json').read_text())
    c=next(c for c in manifest['clips'] if c['clip']==a.clip);old=next(c for c in old_manifest['clips'] if c['clip']==a.clip)
    assert digest(refs/c['reference'])==c['reference_sha256'] and digest(old_refs/old['reference'])==old['reference_sha256']
    with np.load(refs/c['reference']) as z:clock=z['time'].copy();motor=z['finger_joint_positions'].copy();names=z['finger_joint_names'].copy()
    with np.load(old_refs/old['reference']) as z:
        np.testing.assert_array_equal(clock,z['time']);np.testing.assert_array_equal(names,z['finger_joint_names']);base=z['finger_joint_positions'].copy()
    a.output.mkdir(parents=True,exist_ok=False);bank=a.output/'motor_references';bank.mkdir()
    weights=[0.,.125,.25,.5,.75,.875,1.]
    variants=[]
    for weight in weights:
        # Attribute exact endpoints to their source files. Besides avoiding
        # redundant data, this lets matched controls recognize the true source
        # reference rather than a newly serialized numerical near-copy.
        if weight==0.:file=(old_refs/old['reference']).resolve()
        elif weight==1.:file=(refs/c['reference']).resolve()
        else:
            file=bank/('motor_mix_'+str(weight)+'.npz');np.savez(file,time=clock,finger_joint_positions=base+weight*(motor-base),finger_joint_names=names)
        variants.append(dict(path=str(file.resolve()),sha256=digest(file),label='motor_mix_'+str(weight)))
    source=b['pickup_probe']['profiles'];assert len(source)==32
    profiles=[]
    for i in range(32):
        v=copy.deepcopy(source[i]);assert v['parameters']==[0.]*8 and not v.get('ramp',False)
        index=i%len(weights)
        v.update(label='motor_mix_'+str(weights[index])+'_repeat'+str(i//len(weights)),finger_reference_variants={a.clip:variants[index]});profiles.append(v)
    b['pickup_probe']=dict(profiles=profiles,search_rounds=1)
    (a.output/'bundle.json').write_text(json.dumps(b,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,method=__doc__,
        clip=a.clip,candidate_sha256=digest(a.candidate/'bundle.json'),baseline_sha256=digest(a.baseline/'bundle.json'),motor_variants=variants,interpolation_weights=weights,
        body_scene_object_clock_and_control_law_unchanged=True,requires_materialization_and_fresh_native_replay=True),indent=2))
    print('MOTOR_INTERPOLATION_BANK',a.clip,32,flush=True)


if __name__=='__main__':main()
