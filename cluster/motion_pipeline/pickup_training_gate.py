"""Verify six asset-bound physical pickup witnesses before allocating training.

The controls are feasibility witnesses through the existing hand interface,
not a replacement policy or automatic success label for trained rollouts.
"""
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(spec):
    path=Path(spec['path']).expanduser().resolve()
    if not path.is_file() or sha(path)!=spec['sha256']:
        raise ValueError(f'Pickup evidence missing or changed: {path}')
    return path


def validate(assets):
    assets=Path(assets).expanduser().resolve();bundle=json.loads(assets.read_text())
    if 'full_pickup_validation' not in bundle:
        raise ValueError('Training blocked: six full-motion physical pickup and visual-review witnesses are required')
    proof_file=checked(bundle['full_pickup_validation']);proof=json.loads(proof_file.read_text())
    if proof.get('schema')!='six_full_pickup_witnesses_v1':
        raise ValueError('Unknown pickup validation schema')
    refs=Path(bundle['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text())
    clips={c['clip']:c for c in manifest['clips']};expected={f'clip{i:02}' for i in range(1,7)}
    rows={c['clip']:c for c in proof['clips']}
    assert set(clips)==set(rows)==expected and len(proof['clips'])==6
    for name,c in clips.items():
        row=rows[name];reference=refs/c['reference']
        assert sha(reference)==c['reference_sha256']==row['reference_sha256']
        probe_path=checked(row['probe_report']);probe=json.loads(probe_path.read_text())
        assert probe['complete'] and probe['protocol']=='full_trajectory_dynamic_object_pickup_v1'
        assert probe['body_prescribed'] and not probe['policy_evaluated']
        assert not probe.get('diagnostic_body_feedback'),'Materialize offline synthesis and qualify a new fixed-reference replay first'
        assert not probe.get('diagnostic_finger_feedback'),'Freeze finger synthesis and qualify a new fixed-reference replay first'
        assert not probe.get('diagnostic_body_velocity_target'),'Replay-servo diagnostics cannot qualify a training reference'
        assert not probe.get('prescribed_body_constraint_diagnostic'),'Artificial body constraints cannot qualify a training reference'
        assert not probe.get('unmaterialized_finger_reference_variants'),'Bake the finger proposal and revalidate without the diagnostic bank'
        assert not probe.get('unmaterialized_arm_reference_variants'),'Bake the arm proposal and revalidate without the diagnostic bank'
        assert not probe.get('unmaterialized_time_reference_bank'),'Bake the time map and revalidate without the diagnostic bank'
        assert probe.get('articulation_kinematics_flushed_before_step'),'Revalidate after explicit prescribed-state kinematic synchronization'
        assert probe['object_pose_writes_after_initialization']==0 and not probe['artificial_support'] and not probe['disabled_colliders']
        assert probe['gravity']==[0.,0.,-9.81]
        cases=[v for v in probe['cases'] if v['clip']==name and v['data']==row['case_data']]
        assert len(cases)==1;case=cases[0];data=probe_path.parent/case['data']
        assert sha(data)==case['data_sha256']==row['raw_data_sha256']
        assert case['reference_sha256']==c['reference_sha256']
        control=case['profile'];assert len(control['parameters'])==8
        assert control['parameters']==[0.]*8,'Bake the tested hand proposal and revalidate with zero residual commands'
        assert control.get('playback_rate',1.)==1. and control.get('velocity_lead_s',0.)==0.
        assert control.get('diagnostic_preload_scale',0.)==0. and control.get('finger_reference_advance_frames',0)==0
        native_assets=Path(probe['assets_path']);assert sha(native_assets)==probe['assets_sha256']
        native_bundle=json.loads(native_assets.read_text());native_refs=Path(native_bundle['reference_dir'])
        assert sha(native_refs/'manifest.json')==probe['reference_manifest_sha256']
        source=next(v for v in json.loads((native_refs/'manifest.json').read_text())['clips'] if v['clip']==name)
        assert sha(native_refs/source['reference'])==c['reference_sha256']
        for field in ['active_hands','contact_interval','mass_kg']:
            assert c[field]==source[field]
        asset=next(v for v in bundle['clips'] if v['clip']==name)
        for field in ['object','room']:
            assert sha(asset[field])==case[field+'_asset_sha256']
        audit_path=checked(row['mechanical_audit']);audit=json.loads(audit_path.read_text())
        assert audit['complete'] and audit['mechanical_screen_passed'] and audit['task_motion_screen_passed']
        assert audit.get('geometry_sample_rate_hz',0.)>=199. and audit.get('native_contact_limit_screen_passed'),'Dense recorded-state geometry and native contact separations are required'
        assert audit['clip']==name and audit['case_data']==case['data']
        assert audit['raw_report_sha256']==sha(probe_path) and audit['raw_data_sha256']==sha(data)
        assert audit['reference_manifest_sha256']==probe['reference_manifest_sha256']
        assessment=json.loads(checked(row['visual_assessment']).read_text())
        assert assessment['clip']==name and assessment['visual_review_complete']
        assert assessment['raw_data_sha256']==sha(data) and assessment['audit_sha256']==sha(audit_path)
        assert assessment['mechanical_feasibility_trial_passed'] and assessment['observations']
        video=checked(row['review_video']);sheet=checked(row['three_time_sheet'])
        assert assessment['video_sha256']==sha(video)
        render_path=checked(row['render_receipt']);render=json.loads(render_path.read_text())
        assert render['complete'] and max(v['error_px'] for v in render['camera_checks'])<2.
        rendered=[v for v in render['videos'] if v['sha256']==sha(video)]
        assert len(rendered)==1 and rendered[0]['raw_state_sha256']==sha(data)
        assert rendered[0]['reference_sha256']==c['reference_sha256']
        assert len(assessment['reviewed_playback_sample_times_s'])>=3
        assert sheet.stat().st_size>0
    return dict(schema=proof['schema'],proof_path=str(proof_file),proof_sha256=sha(proof_file),
                validated_clips=sorted(clips),scope='Physical pickup under prescribed body tracking; no free-body balance or learned-policy success certificate',
                tested_hand_controls_are_feasibility_witnesses_not_policy=True)
