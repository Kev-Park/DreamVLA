"""Test load-transfer timing of measured passive-joint drive compensation.

A statically curled joint can be held by an opening drive command under load.
That equilibrium command need not acquire the grasp from an open hand. Derive
large passive deflections from native data, test delayed compensation after
observed load transfer, and optionally sustain the opening drive through release.
Only motor-reference data varies; body, physical prior, object, scene and clock
remain fixed. Every outcome is an unqualified proposal until frozen and replayed.
"""
import argparse,copy,json,subprocess,sys
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest


def smooth(x):
    x=np.clip(x,0.,1.);return x*x*x*(10+x*(-15+6*x))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['probe','audit','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True);a=p.parse_args()
    raw=json.loads((a.probe/'report.json').read_text());assert raw['complete']
    case,=[c for c in raw['cases'] if c['clip']==a.clip and c['data']==a.case_data]
    trace=a.probe/case['data'];assert digest(trace)==case['data_sha256']
    audit=json.loads(a.audit.read_text());assert audit['task_motion_screen_passed'] and audit['raw_data_sha256']==digest(trace) and audit['raw_report_sha256']==digest(a.probe/'report.json')
    assets=Path(raw['assets_path']);assert digest(assets)==raw['assets_sha256']
    bundle=json.loads(assets.read_text());refs=Path(bundle['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text())
    assert digest(refs/'manifest.json')==raw['reference_manifest_sha256']
    c=next(c for c in manifest['clips'] if c['clip']==a.clip)
    assert c['reference_sha256']==case['reference_sha256']
    profile=case['profile'];assert profile['diagnostic_preload_scale']==0. and profile['playback_rate']==1. and profile['velocity_lead_s']==0. and profile['finger_reference_advance_frames']==0
    static=Path(c['finger_motor_reference']['source_static_data']);assert digest(static)==c['finger_motor_reference']['source_static_data_sha256']
    with np.load(static) as z:
        held=np.median(z['qpos'][-10:,36:],axis=0);command=z['finger_target'].copy();names=z['joint_names'][29:].copy()
    assert command.shape==held.shape==(14,)
    gains=raw['finger_gains'];kp=np.array(gains['joint_stiffness'])[0];effort=np.array(gains['joint_effort_limits'])[0]
    passive=abs(command-held)>2*effort/kp
    active=np.array([any(str(name).startswith(s+'_') for s in c['active_hands']) for name in names]);passive &=active
    assert passive.any(),'No measured large passive drive deflection; this proposal family does not apply'
    with np.load(a.audit.parent/'support_contact_masks.npz') as z:
        clock=z['time'].copy();loaded=z['unsupported_carry']&~z['actual_support']&z['required_hand_contact']&(z['object_error_m']<.05)
    n=max(1,int(np.ceil(.15/float(np.median(np.diff(clock))))))
    first=next(i for i in range(len(loaded)-n) if loaded[i:i+n].all())
    transfer=float(clock[first+n-1])
    a.output.mkdir(parents=True,exist_ok=False)
    baseline=a.output/'materialized_source'
    subprocess.run([sys.executable,'-m','cluster.motion_pipeline.materialize_probe_motor_reference','--probe',str(a.probe),'--clip',a.clip,'--case-data',a.case_data,'--output',str(baseline)],check=True)
    bm=json.loads((baseline/'references/manifest.json').read_text());bc=next(v for v in bm['clips'] if v['clip']==a.clip)
    with np.load(baseline/'references'/bc['reference']) as z:data={k:z[k].copy() for k in z.files}
    t=data['time'];base=data['finger_joint_positions'];capture=data['finger_physical_joint_positions']+data.get('finger_velocity_feedforward_rad',np.zeros_like(base))
    np.testing.assert_array_equal(data['finger_joint_names'],names)
    release=c.get('contact_release_evidence');recipes=[(None,False)]
    if release:recipes.append((None,True))
    recipes.extend((delay,hold) for delay in [0.,.25,.5] for hold in ([False,True] if release else [False]))
    profiles=[];records=[];bank=a.output/'motor_references';bank.mkdir()
    for i,(delay,hold) in enumerate(recipes):
        q=copy.deepcopy(profile);q['label']='source_control' if i==0 else f'load_delay_{delay}_release_hold_{hold}'
        q['per_clip']={v['clip']:(profile['parameters'] if i==0 and v['clip']==a.clip else [0.]*8) for v in manifest['clips']}
        q['parameters']=[0.]*8
        if i==0:path=(refs/c['reference']).resolve()
        else:
            values=base.copy()
            if delay is not None:
                blend=smooth((t-(transfer+delay-.4))/.4)
                values[:,passive]=capture[:,passive]+(base[:,passive]-capture[:,passive])*blend[:,None]
            if hold:
                begin,depart=np.array(release['finger_opening_interval_frames'])/30
                finish=release['neutral_return_frame']/30
                prior=(t>=begin-.2)&(t<begin-.05);assert prior.any()
                bias=np.median((base-capture)[prior],axis=0)
                tail=t>=begin;opening=capture[tail]+bias
                free=smooth((t[tail]-depart)/max(finish-depart,1/30))
                opening=(1-free[:,None])*opening+free[:,None]*base[0]
                values[np.ix_(tail,passive)]=opening[:,passive]
            path=bank/f'variant{i}.npz';np.savez(path,time=t,finger_joint_positions=values,finger_joint_names=names)
        spec=dict(path=str(path.resolve()),sha256=digest(path),label=q['label'])
        q['finger_reference_variants']={a.clip:spec};profiles.append(q)
        records.append(dict(profile=i,delay_after_measured_transfer_s=delay,sustain_opening_drive_through_release=hold,reference=spec))
    bundle['pickup_probe']=dict(profiles=profiles,search_rounds=1)
    (a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
    evidence=dict(method=__doc__,clip=a.clip,source_report_sha256=digest(a.probe/'report.json'),source_case_sha256=digest(trace),source_audit_sha256=digest(a.audit),static_grasp_sha256=digest(static),passive_joints=names[passive].tolist(),static_motor_minus_physical_rad=(command-held).tolist(),selection_threshold_rad=(2*effort/kp).tolist(),measured_sustained_load_transfer_s=transfer,body_scene_object_and_clock_unchanged=True,variants=records,requires_materialization_and_zero_residual_replay=True)
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence),indent=2))
    print('GRASP_LOAD_BIAS_BANK',a.clip,evidence['passive_joints'],transfer,len(profiles),flush=True)


if __name__=='__main__':main()
