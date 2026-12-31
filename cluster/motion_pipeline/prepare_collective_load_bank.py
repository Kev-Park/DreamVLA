"""Test coordinated digit preload relief after an observed unsupported carry.

Keep the complete acquisition and all body/scene/object/timing inputs fixed.
Use measured physical fingers, velocity and applied torque only to propose
bounded effective motor targets for one or both loaded hands. This changes
reference commands, never native gains, force limits, policy or task gates.
Retain exact-source baselines in the original physics layout. A selected
diagnostic requires materialization and fresh zero-residual qualification.
"""
import argparse, copy, json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest
from .prepare_native_contact_command_bank import bounded_local_load, smooth


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['probe','audit','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True)
    a=p.parse_args();raw=json.loads((a.probe/'report.json').read_text())
    checked=json.loads(a.audit.read_text());assert raw['complete'] and checked['task_motion_screen_passed']
    assert digest(a.probe/'report.json')==checked['raw_report_sha256']
    case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data']==a.case_data]
    trace=a.probe/case['data'];assert digest(trace)==case['data_sha256']==checked['raw_data_sha256']
    assets=Path(raw['assets_path']);assert digest(assets)==raw['assets_sha256']
    bundle=json.loads(assets.read_text());refs=Path(bundle['reference_dir'])
    assert digest(refs/'manifest.json')==raw['reference_manifest_sha256']
    manifest=json.loads((refs/'manifest.json').read_text());c=next(v for v in manifest['clips'] if v['clip']==a.clip)
    assert digest(refs/c['reference'])==c['reference_sha256']==case['reference_sha256']
    assert case['profile']['parameters']==[0.]*8 and not case.get('finger_reference_variant')
    with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
    t=data['time'];base=data['finger_joint_positions'];names=data['finger_joint_names'].tolist()
    with np.load(trace) as z:
        clock=z['time'].copy()
        physical=np.stack([np.interp(t,clock,z['qpos'][:,36+j]) for j in range(14)],-1)
        torque=np.stack([np.interp(t,clock,z['finger_torque'][:,j]) for j in range(14)],-1)
    with np.load(a.audit.parent/'support_contact_masks.npz') as z:
        np.testing.assert_array_equal(clock,z['time'])
        good=z['unsupported_carry']&~z['actual_support']&z['required_hand_contact']&(z['object_error_m']<.05)
    width=max(1,int(round(.15/np.median(np.diff(clock)))))
    runs=np.flatnonzero(np.convolve(good.astype(int),np.ones(width,dtype=int),'valid')==width)
    assert len(runs);transfer=float(clock[runs[0]+width-1])
    kp=np.array(raw['finger_gains']['joint_stiffness']);kd=np.array(raw['finger_gains']['joint_damping'])
    for g in [kp,kd]:np.testing.assert_allclose(g,np.tile(g[0],(len(g),1)))
    kp,kd=kp[0],kd[0];assert (kp>0).all()
    ff=np.gradient(physical,t,axis=0)*(kd/kp)
    lo=np.array(raw['finger_target_limits_rad']['lower']);hi=np.array(raw['finger_target_limits_rad']['upper'])
    finish=c['contact_release_evidence']['neutral_return_frame']/30
    recipes=[None]+[(fraction,sides,delay) for delay in [0.,.35] for sides in [('left',),('right',),('left','right')] for fraction in [0.,.25,.5,.75,1.]]
    slot=int(case['env_id'])//len(manifest['clips']);recipes.insert(slot,None)
    assert len(recipes)==32
    a.output.mkdir(parents=True,exist_ok=False);bank=a.output/'motor_references';bank.mkdir()
    profiles=[];records=[]
    for i,recipe in enumerate(recipes):
        if recipe is None:
            path=(refs/c['reference']).resolve();label='exact_source_baseline';columns=[];onset=transfer
        else:
            fraction,sides,delay=recipe;onset=transfer+delay
            columns=[j for j,n in enumerate(names) if any(n.startswith(s+'_') for s in sides if s in c['active_hands'])]
            assert columns
            weight=smooth((t-onset)/.35)*(1-smooth((t-finish)/.35))
            values=bounded_local_load(base,columns,physical+ff+fraction*torque/kp,weight,lo,hi)
            np.testing.assert_array_equal(values[t<=onset],base[t<=onset])
            np.testing.assert_array_equal(values[:,[j for j in range(14) if j not in columns]],base[:,[j for j in range(14) if j not in columns]])
            path=bank/f'variant{i}.npz';np.savez(path,time=t,finger_joint_positions=values,finger_joint_names=np.array(names))
            label=f'load_fraction_{fraction}_{"_".join(sides)}_delay{delay}'
        spec=dict(path=str(path.resolve()),sha256=digest(path),label=label)
        profile=copy.deepcopy(case['profile']);profile.update(label=label,parameters=[0.]*8,finger_reference_variants={a.clip:spec},per_clip={v['clip']:[0.]*8 for v in manifest['clips']})
        profiles.append(profile);records.append(dict(profile=i,recipe=recipe,onset_s=onset,selected_joint_names=[names[j] for j in columns],reference=spec))
    bundle['pickup_probe']=dict(profiles=profiles,search_rounds=1)
    (a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
    evidence=dict(method=__doc__,clip=a.clip,source_report_sha256=digest(a.probe/'report.json'),source_case_sha256=digest(trace),source_audit_sha256=digest(a.audit),sustained_unsupported_transfer_s=transfer,baseline_original_slot=slot,variants=records,physics_and_acquisition_unchanged=True,requires_materialization_and_zero_residual_replay=True)
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence),indent=2))
    print('COLLECTIVE_LOAD_BANK',a.clip,transfer,len(profiles),flush=True)


if __name__=='__main__':main()
