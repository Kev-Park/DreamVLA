"""Audit physical pre-intervention comparability without rewriting raw receipts."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest
from .matched_replay_metrics import prefix_comparison


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--probe',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--baseline-probe',type=Path,help='Fresh control from the same physical GPU and attributed actor slot');a=p.parse_args()
    raw=json.loads((a.probe/'report.json').read_text());assert raw['complete'] and raw.get('matched_slot_source')
    assert len(raw['recorded_environment_selection'])==1
    rows=raw['cases'];baseline,=[c for c in rows if c['search_iteration']==0]
    baseline_probe=a.probe;baseline_report=raw
    if a.baseline_probe:
        baseline_probe=a.baseline_probe;baseline_report=json.loads((baseline_probe/'report.json').read_text());assert baseline_report['complete']
        assert baseline_report['recorded_environment_selection']==raw['recorded_environment_selection']
        for key in ['reference_manifest_sha256','physics_dt_s','finger_gains','gravity','native_object_mass_kg']:
            assert baseline_report[key]==raw[key]
        assert len(baseline_report['profiles'])==len(raw['profiles'])
        baseline,=baseline_report['cases'];assert not baseline.get('finger_reference_variant')
        left=json.loads((a.probe.parent/'job.json').read_text());right=json.loads((baseline_probe.parent/'job.json').read_text())
        assert left['gpu']==right['gpu'],'Pair fresh controls on the same physical device'
        for c in rows:
            for key in ['env_id','reference_sha256','object_asset_sha256','room_asset_sha256']:assert c[key]==baseline[key]
    assert all(c['env_id']==baseline['env_id'] for c in rows)
    assert digest(baseline_probe/baseline['data'])==baseline['data_sha256']
    with np.load(baseline_probe/baseline['data']) as z:base=dict(z)
    result=[]
    for case in rows:
        file=a.probe/case['data'];assert digest(file)==case['data_sha256']
        with np.load(file) as z:data=dict(z)
        metrics=prefix_comparison(base,data);n=metrics['prefix_samples']
        exact=all(np.array_equal(base[k][:n],data[k][:n]) for k in ['qpos','object_pose_wxyz','object_velocity','finger_target','finger_controller_reference'])
        result.append(dict(case_data=case['data'],case_sha256=case['data_sha256'],iteration=case['search_iteration'],label=case['profile']['label'],
                           finger_reference_variant=case.get('finger_reference_variant'),prefix=metrics,physical_and_command_prefix_bitwise_equal=exact,
                           final_object_error_m=case['final_object_error_m'],near_reference_lift_fraction=case['close_to_reference_during_lift_fraction'],
                           required_hand_contact_fraction=case['both_required_hands_contact_fraction_during_lift'],maximum_sdk_hand_penetration_m=case['maximum_native_hand_object_penetration_m']))
    candidates=[c for c in result if c['final_object_error_m']<.06 and c['near_reference_lift_fraction']>=.95 and c['required_hand_contact_fraction']>=.95]
    best=min(candidates,key=lambda c:c['maximum_sdk_hand_penetration_m']) if candidates else None
    a.output.mkdir(parents=True,exist_ok=False)
    output=dict(complete=True,accepted=False,training_gate_passed=False,source_report=str((a.probe/'report.json').resolve()),source_report_sha256=digest(a.probe/'report.json'),
                baseline_report=str((baseline_probe/'report.json').resolve()),baseline_report_sha256=digest(baseline_probe/'report.json'),baseline_data_sha256=baseline['data_sha256'],
                source_slot=raw['recorded_environment_selection'][0],cases=result,best_task_like_case=best,
                limitations=['Diagnostic task-like ranking is not the independent full pickup audit.','Matching slot/layout does not guarantee reset determinism.','Quaternion comparisons in this sidecar normalize both operands; original raw receipts are preserved.','A chosen motor proposal must be materialized and revalidated with zero diagnostic controls.'],
                generator_sha256=digest(Path(__file__)),generator_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    (a.output/'report.json').write_text(json.dumps(output,indent=2));print('MATCHED_REPLAY_AUDIT',[(c['iteration'],c['prefix']['physical_prefix_comparable'],c['maximum_sdk_hand_penetration_m']) for c in result],flush=True)


if __name__=='__main__':main()
