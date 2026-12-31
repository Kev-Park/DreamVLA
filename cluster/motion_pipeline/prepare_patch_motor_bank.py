"""Reacquire a displaced contact patch with bounded native finger-drive data.

Search the two flexion coordinates of the measured load-bearing digit while
retaining the new body path and every other drive. Both signs and antagonistic
combinations are included: geometric clearance alone does not establish that a
previous equilibrium command can acquire a new grasp. These are unqualified
full-approach motor proposals, never policy changes or physical certificates.
"""
import argparse,copy,json,subprocess
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest
from .prepare_native_contact_command_bank import smooth,bounded_local_offset


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['candidate','source-native','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);a=p.parse_args()
    b=json.loads((a.candidate/'bundle.json').read_text());refs=Path(b['reference_dir'])
    manifest=json.loads((refs/'manifest.json').read_text());c=next(v for v in manifest['clips'] if v['clip']==a.clip)
    proposal=c['grasp_patch_retarget'];assert digest(a.source_native)==proposal['source_case_sha256']
    raw=json.loads((a.source_native.parent/'report.json').read_text());assert raw['complete']
    source_case,=[v for v in raw['cases'] if v['data']==a.source_native.name and v['clip']==a.clip]
    assert source_case['data_sha256']==digest(a.source_native)
    source_assets=Path(raw['assets_path']);assert digest(source_assets)==raw['assets_sha256']
    source_bundle=json.loads(source_assets.read_text());source_refs=Path(source_bundle['reference_dir'])
    assert digest(source_refs/'manifest.json')==raw['reference_manifest_sha256']
    source_clip=next(v for v in json.loads((source_refs/'manifest.json').read_text())['clips'] if v['clip']==a.clip)
    assert c['kinematic_calibration']==source_clip['kinematic_calibration'] and c['mass_kg']==source_clip['mass_kg']
    for key in ['room','object']:
        assert digest(next(v for v in b['clips'] if v['clip']==a.clip)[key])==digest(next(v for v in source_bundle['clips'] if v['clip']==a.clip)[key])
    with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
    with np.load(source_refs/source_clip['reference']) as z:
        np.testing.assert_array_equal(data['finger_joint_positions'],z['finger_joint_positions'])
        np.testing.assert_array_equal(data['time'],z['time']);np.testing.assert_array_equal(data['object_pose_wxyz'],z['object_pose_wxyz'])
    side=proposal['side'];digit=max(proposal['required_digits'],key=lambda d:proposal['measured_digit_loads_N'][d])
    names=data['finger_joint_names'].tolist();columns=[j for j,n in enumerate(names) if str(n).startswith(side+'_hand_'+digit+'_')][-2:];assert len(columns)==2
    limits=raw['finger_target_limits_rad'];np.testing.assert_array_equal(names,limits['names'])
    lower,upper=np.array(limits['lower']),np.array(limits['upper'])
    t=data['time'];base=data['finger_joint_positions'];first=proposal['first_measured_contact_s']
    opening=c['contact_release_evidence']['finger_opening_interval_frames'][0]/30
    onset=max(0.,first-.7);weight=smooth((t-onset)/.6)*(1-smooth((t-opening)/.15))
    grid=[(x,y) for x in [-.3,-.15,0.,.15,.3] for y in [-.3,-.15,0.,.15,.3]]
    grid.extend([(-.05,0.),(.05,0.),(0.,-.05),(0.,.05),(-.05,.05),(.05,-.05)])
    baseline_slot=int(source_case['env_id'])//len(manifest['clips']);grid.insert(baseline_slot,(0.,0.));assert len(grid)==32
    a.output.mkdir(parents=True,exist_ok=False);bank=a.output/'motor_references';bank.mkdir();profiles=[];variants=[]
    for i,delta in enumerate(grid):
        values=base.copy()
        for column,amount in zip(columns,delta):
            values=bounded_local_offset(values,[column],[float(np.sign(amount))],abs(amount),weight,lower,upper)
        np.testing.assert_array_equal(values[t<=onset],base[t<=onset])
        np.testing.assert_array_equal(values[t>=opening+.15],base[t>=opening+.15])
        rest=[j for j in range(14) if j not in columns];np.testing.assert_array_equal(values[:,rest],base[:,rest])
        if delta==(0.,0.):path=(refs/c['reference']).resolve()
        else:
            path=bank/f'variant{i}.npz';np.savez(path,time=t,finger_joint_positions=values,finger_joint_names=np.array(names))
        spec=dict(path=str(path.resolve()),sha256=digest(path),label=f'patch_flexion_{delta[0]}_{delta[1]}')
        profiles.append(dict(label=spec['label'],parameters=[0.]*8,ramp=False,playback_rate=1.,finger_reference_variants={a.clip:spec}))
        variants.append(dict(profile=i,offsets_rad=list(delta),reference=spec))
    b['pickup_probe']=dict(profiles=profiles,search_rounds=1);b.pop('full_pickup_validation',None)
    (a.output/'bundle.json').write_text(json.dumps(b,indent=2))
    evidence=dict(method=__doc__,clip=a.clip,source_patch_report_sha256=digest(a.candidate/'report.json'),source_native_sha256=digest(a.source_native),selected_joint_names=[names[j] for j in columns],onset_s=onset,full_bias_time_s=onset+.6,bias_removed_by_s=opening+.15,baseline_original_slot=baseline_slot,other_commands_body_object_scene_clock_and_native_actuation_unchanged=True,variants=variants,requires_materialization_and_fresh_zero_residual_replay=True)
    evidence.update(source_patch_report_path=str((a.candidate/'report.json').resolve()),source_native_path=str(a.source_native.resolve()),source_native_report_sha256=digest(a.source_native.parent/'report.json'),generator_sha256=digest(Path(__file__)),generator_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence),indent=2))
    print('PATCH_MOTOR_BANK',a.clip,evidence['selected_joint_names'],len(profiles),flush=True)


if __name__=='__main__':main()
