"""Prepare one attributed actor for offline contact-driven motor synthesis.

Preserve all physical scene contexts, their reference controls and selected
actor slot. Native fingers/object remain dynamic. This diagnostic must never
qualify training; useful motor commands require materialization and new replay.
"""
import argparse,copy,json
from pathlib import Path
from .reference_diagnostics import digest


def main(mode='finger'):
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['probe','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True);a=p.parse_args()
    report=a.probe/'report.json';raw=json.loads(report.read_text());assert raw['complete']
    case,=[c for c in raw['cases'] if c['clip']==a.clip and c['data']==a.case_data]
    assert digest(a.probe/a.case_data)==case['data_sha256']
    assets=Path(raw['assets_path']);assert digest(assets)==raw['assets_sha256']
    b=json.loads(assets.read_text());settings=b['pickup_probe'];assert len(settings['profiles'])==32 and settings.get('search_rounds',1)==1
    assert not settings.get('profile_schedule') and not settings.get('diagnostic_preload_hypotheses') and not b.get('pickup_body_prescription_diagnostic')
    assert not raw.get('diagnostic_body_feedback') and not raw.get('diagnostic_finger_feedback')
    for profile in settings['profiles']:
        for values in [profile.get('parameters',[0.]*8),*profile.get('per_clip',{}).values()]:assert values==[0.]*8
        assert not profile.get('finger_reference_variants') and profile.get('playback_rate',1.)==1.
    manifest=json.loads((Path(b['reference_dir'])/'manifest.json').read_text())
    assert digest(Path(b['reference_dir'])/'manifest.json')==raw['reference_manifest_sha256']
    clips=[c['clip'] for c in manifest['clips']];assert len(clips)==6
    eid=case['env_id'];slot=eid//6
    assert clips[eid%6]==a.clip
    assert mode in ['finger','body_velocity','pre_step']
    settings.update(record_env_ids=[eid],matched_slot_source=dict(env_id=eid,clip=a.clip,profile_slot=slot,source_report_sha256=digest(report),source_case_sha256=case['data_sha256']))
    key={'finger':'finger_contact_projection_env_ids','body_velocity':'body_velocity_target_env_ids','pre_step':'pre_step_native_link_env_ids'}[mode]
    settings[key]=[eid]
    b.pop('full_pickup_validation',None)
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'bundle.json').write_text(json.dumps(b,indent=2))
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,method=__doc__,diagnostic_mode=mode,selected_environment_id=eid,source_report_sha256=digest(report),source_case=copy.deepcopy(case),source_assets_sha256=digest(assets),required_next_step='No diagnostic result qualifies training. Investigate measurements, preserve source and require unchanged-protocol replay.'),indent=2))


if __name__=='__main__':main()
