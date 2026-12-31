"""Compare motor proposals in one attributed simulation slot and full layout.

All 192 physical contexts remain simulated. Only the selected proposal's slot
changes between complete resets; unrelated slots retain source zero controls.
Record only the selected actor after each replay to avoid redundant raw files.
Bracket alternatives with exact source controls. This improves attribution,
but reset nondeterminism still requires checking the unchanged motion prefix.
"""
import argparse,copy,json,subprocess
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest


def matched_schedule(baseline,slot,bank_profiles,selected,count,clip,reference_sha):
    base=copy.deepcopy(baseline);base.pop('finger_reference_variants',None)
    assert base['parameters']==[0.]*8 and base.get('playback_rate',1.)==1.
    assert not any(base.get(k,0.) for k in ['diagnostic_body_feedback_gain','diagnostic_preload_scale'])
    schedule=[]
    for index in selected:
        rows=[dict(copy.deepcopy(base),label='Unchanged matched-layout context') for _ in range(count)]
        proposal=copy.deepcopy(bank_profiles[index]);assert proposal['parameters']==[0.]*8
        assert set(proposal.get('finger_reference_variants',{}))=={clip}
        if proposal['finger_reference_variants'][clip]['sha256']==reference_sha:
            proposal=copy.deepcopy(base);proposal['label']='Matched source baseline'
        rows[slot]=proposal;schedule.append(rows)
    if len(schedule)>1:assert not schedule[0][slot].get('finger_reference_variants') and not schedule[-1][slot].get('finger_reference_variants'),'Bracket with exact controls'
    return schedule


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['bank','probe','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True)
    p.add_argument('--profiles',type=int,nargs='+',required=True);a=p.parse_args();assert 1<=len(a.profiles)<=6
    raw=json.loads((a.probe/'report.json').read_text());assert raw['complete']
    case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data']==a.case_data]
    trace=a.probe/a.case_data;assert digest(trace)==case['data_sha256']
    source_assets=Path(raw['assets_path']);assert digest(source_assets)==raw['assets_sha256']
    source=json.loads(source_assets.read_text());bundle=json.loads((a.bank/'bundle.json').read_text())
    refs=Path(bundle['reference_dir']);assert refs==Path(source['reference_dir']) and digest(refs/'manifest.json')==raw['reference_manifest_sha256']
    manifest=json.loads((refs/'manifest.json').read_text());clip=next(v for v in manifest['clips'] if v['clip']==a.clip)
    count=len(raw['profiles']);assert count==32 and len(manifest['clips'])==6
    slot=int(case['env_id'])//6;assert 0<=slot<count
    rows=bundle['pickup_probe']['profiles'];assert all(0<=i<len(rows) for i in a.profiles)
    schedule=matched_schedule(case['profile'],slot,rows,a.profiles,count,a.clip,clip['reference_sha256'])
    original=np.load(refs/clip['reference']);clock=original['time'];base=original['finger_joint_positions'];interventions=[]
    for i,profiles in enumerate(schedule):
        spec=profiles[slot].get('finger_reference_variants',{}).get(a.clip)
        if not spec:interventions.append(None);continue
        path=Path(spec['path']);assert digest(path)==spec['sha256']
        with np.load(path) as z:
            np.testing.assert_array_equal(z['time'],clock);values=z['finger_joint_positions']
            changed=np.flatnonzero((abs(values-base)>1e-8).any(1));assert len(changed)
            interventions.append(float(clock[max(0,changed[0]-1)]))
    original.close()
    match=dict(env_id=int(case['env_id']),clip=a.clip,profile_slot=slot,source_native_path=str(trace.resolve()),source_native_sha256=digest(trace),source_report_sha256=digest(a.probe/'report.json'))
    bundle['pickup_probe']=dict(profiles=schedule[0],profile_schedule=schedule,search_rounds=len(schedule),record_env_ids=[int(case['env_id'])],matched_slot_source=match)
    bundle.pop('full_pickup_validation',None);a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
    evidence=dict(method=__doc__,source_bank_path=str(a.bank.resolve()),source_bank_bundle_sha256=digest(a.bank/'bundle.json'),source=match,selected_bank_profiles=a.profiles,
                  first_command_changes_s=interventions,simulated_environments=count*6,recorded_environments=1,physics_layout_reference_and_actuation_unchanged=True,
                  fresh_process_single_replay=len(schedule)==1,requires_same_device_fresh_baseline_comparison=len(schedule)==1,
                  generator_sha256=digest(Path(__file__)),generator_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence),indent=2))
    print('MATCHED_SLOT_REPLAYS',match,len(schedule),interventions,flush=True)


if __name__=='__main__':main()
