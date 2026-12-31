"""Test coordinated release lead while preserving the original finger path.

Advance only the closing-to-opening motor waveform near a measured supported
placement. Keep body, scene, independent object, physical-pose prior and native
actuation unchanged. Four repetitions of eight leads retain the 32-profile
physics layout. No bank or measured endpoint qualifies a training reference:
materialize any useful proposal and repeat all physical/visual checks.
"""
import argparse,copy,json,subprocess
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest
from .prepare_native_contact_command_bank import smooth


def release_clock(t,opening,departure,lead):
    begin=opening-lead-.1
    weight=smooth((t-begin)/.1)*(1-smooth((t-departure)/.5))
    clock=t+lead*weight
    assert np.diff(clock).min()>0.
    return clock,begin


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['probe','audit','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True);a=p.parse_args()
    raw=json.loads((a.probe/'report.json').read_text());assert raw['complete'] and not raw['disabled_colliders']
    case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data']==a.case_data]
    trace=a.probe/a.case_data;assert digest(trace)==case['data_sha256']
    checked=json.loads(a.audit.read_text());assert checked['task_motion_screen_passed'] and checked['raw_data_sha256']==digest(trace)
    assert not case.get('finger_reference_variant'),'Materialize source bank controls first'
    assets=Path(raw['assets_path']);assert digest(assets)==raw['assets_sha256'];bundle=json.loads(assets.read_text())
    refs=Path(bundle['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());assert digest(refs/'manifest.json')==raw['reference_manifest_sha256']
    c=next(v for v in manifest['clips'] if v['clip']==a.clip);reference=refs/c['reference'];assert digest(reference)==case['reference_sha256']==c['reference_sha256']
    with np.load(reference) as z:t=z['time'].copy();base=z['finger_joint_positions'].copy();names=z['finger_joint_names'].copy()
    release=c['contact_release_evidence'];assert release['observed_supported_release'] and release['source_video_review']
    opening,departure=np.array(release['finger_opening_interval_frames'])/30
    with np.load(trace) as z:
        stamps=z['time'];load=z['object_environment_contact_force'][:,2]
        speed=np.linalg.norm(z['object_velocity'][:,:3],axis=-1) if 'object_velocity' in z else np.linalg.norm(np.gradient(z['object_pose_wxyz'][:,:3],stamps,axis=0),axis=-1)
        stable=(stamps>=opening-.5)&(stamps<=opening+.5)&(load>.8*c['mass_kg']*9.81)&(speed<.15)
        width=max(1,int(round(.05/np.median(np.diff(stamps)))))
        spans=np.flatnonzero(np.convolve(stable.astype(int),np.ones(width,dtype=int),'valid')==width);assert len(spans),'No measured stable supported placement around the declared release'
        support=float(stamps[spans[0]])
    grid=[v for _ in range(4) for v in [0.,.025,.05,.075,.1,.125,.15,.2]]
    slot=int(case['env_id'])//len(manifest['clips']);grid[0],grid[slot]=grid[slot],grid[0]
    a.output.mkdir(parents=True,exist_ok=False);bank=a.output/'motor_references';bank.mkdir();profiles=[];records=[]
    for i,lead in enumerate(grid):
        clock,begin=release_clock(t,float(opening),float(departure),lead)
        values=np.column_stack([np.interp(clock,t,base[:,j]) for j in range(14)])
        np.testing.assert_array_equal(values[t<=begin],base[t<=begin])
        np.testing.assert_array_equal(values[t>=departure+.5],base[t>=departure+.5])
        if lead==0.:path=reference.resolve()
        else:
            path=bank/f'variant{i}.npz';np.savez(path,time=t,finger_joint_positions=values,finger_joint_names=names)
        spec=dict(path=str(path.resolve()),sha256=digest(path),label=f'coordinated_release_lead_{lead}_repeat{i//8}')
        profile=copy.deepcopy(case['profile']);assert profile['parameters']==[0.]*8 and profile.get('playback_rate',1.)==1.
        profile.update(label=spec['label'],finger_reference_variants={a.clip:spec});profiles.append(profile)
        records.append(dict(profile=i,lead_s=lead,source_clock_rate_min=float((np.diff(clock)/np.diff(t)).min()),source_clock_rate_max=float((np.diff(clock)/np.diff(t)).max()),commands_fixed_before_s=begin,reference=spec))
    bundle['pickup_probe']=dict(profiles=profiles,search_rounds=1);bundle.pop('full_pickup_validation',None)
    (a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
    evidence=dict(method=__doc__,source_native_path=str(trace.resolve()),source_native_sha256=digest(trace),source_audit_sha256=digest(a.audit),source_reference_sha256=digest(reference),source_native_report_sha256=digest(a.probe/'report.json'),
                  declared_opening_s=float(opening),measured_stable_support_s=support,stable_support_measurement='Upward native environment load >80% object weight and speed <0.15m/s sustained for 0.05s',
                  baseline_original_slot=slot,variants=records,all_fingers_share_one_monotone_path_clock=True,body_object_scene_physical_pose_prior_and_native_actuation_unchanged=True,requires_materialization_and_fresh_zero_residual_replay=True,
                  generator_sha256=digest(Path(__file__)),generator_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence),indent=2))
    print('RELEASE_LATENCY_BANK',a.clip,'declared',opening,'native support',support,flush=True)


if __name__=='__main__':main()
