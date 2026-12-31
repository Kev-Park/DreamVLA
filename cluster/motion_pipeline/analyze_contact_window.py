"""Rank first-contact repairs without mistaking a repaired prefix for a pickup.

All later contacts and object errors remain visible. A useful prefix still
requires materialization, fresh zero-control replay, dense full-task audit and
paired visual comparison. Cross-device controls are not causal certificates.
"""
import argparse,json,subprocess
from pathlib import Path

import numpy as np
from .reference_diagnostics import digest
from .matched_replay_metrics import prefix_comparison


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['bank','probe','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();bank=json.loads((a.bank/'report.json').read_text());e=bank['evidence']
    raw=json.loads((a.probe/'report.json').read_text());assert raw['complete']
    assert digest(raw['assets_path'])==raw['assets_sha256']
    source=Path(e['source_native_path']).parent
    original=json.loads((source/'report.json').read_text())
    assert digest(source/'report.json')==e['source_native_report_sha256']
    assert raw['reference_manifest_sha256']==original['reference_manifest_sha256']
    source_gpu=json.loads((source.parent/'job.json').read_text())['gpu']
    proposal_gpu=json.loads((a.probe.parent/'job.json').read_text())['gpu']
    hands=np.array([any(n.startswith(s+'_hand_') or n in [s+'_wrist_yaw_link',s+'_rubber_hand'] for s in ['left','right']) for n in raw['robot_contact_filter_bodies']])
    rows=[]
    for case in raw['cases']:
        original_case,=[v for v in original['cases'] if v['env_id']==case['env_id']]
        assert original_case['reference_sha256']==case['reference_sha256']
        file=a.probe/case['data'];basefile=source/original_case['data']
        assert digest(file)==case['data_sha256'] and digest(basefile)==original_case['data_sha256']
        with np.load(file) as z,np.load(basefile) as base:
            depth=np.maximum(0.,-z['native_contact_min_separation'])
            prefix=z['time']<=e['end_s']+1e-9
            hand=float(depth[prefix][:,hands].max(initial=0.))
            nonhand=float(depth[prefix][:,~hands].max(initial=0.))
            changes=prefix_comparison(base,z)
        rows.append(dict(case_data=case['data'],raw_data_sha256=case['data_sha256'],env_id=case['env_id'],
                         maximum_hand_depth_through_repaired_window_m=hand,maximum_nonhand_depth_through_repaired_window_m=nonhand,
                         prefix_native_limit_screen_only=hand<.003 and nonhand<.001,
                         complete_trace_maximum_sdk_hand_depth_m=case['maximum_native_hand_object_penetration_m'],
                         final_object_error_m=case['final_object_error_m'],near_reference_lift_fraction=case['close_to_reference_during_lift_fraction'],
                         full_task_audit_pending=True,source_slot_prefix_comparison=changes,
                         source_and_proposal_same_physical_gpu=source_gpu==proposal_gpu,
                         finger_reference_variant=case.get('finger_reference_variant')))
    task_like=[v for v in rows if v['final_object_error_m']<.05 and v['near_reference_lift_fraction']>=.8]
    ranked=sorted(task_like,key=lambda v:(not v['prefix_native_limit_screen_only'],v['maximum_hand_depth_through_repaired_window_m'],v['complete_trace_maximum_sdk_hand_depth_m']))
    a.output.mkdir(parents=True,exist_ok=False)
    report=dict(complete=True,accepted=False,training_gate_passed=False,method=__doc__,
                source_bank_report_sha256=digest(a.bank/'report.json'),source_probe_report_sha256=digest(a.probe/'report.json'),
                repaired_interval_s=[e['onset_s'],e['end_s']],selected_digit=e['selected_digit'],cases=rows,
                task_like_ranked=ranked,prefix_only_passing_count=sum(v['prefix_native_limit_screen_only'] for v in rows),
                limitations=['A prefix screen cannot qualify a full pickup.','Full-task support/contact, geometry and visual checks remain mandatory.','Unmatched physical GPUs or divergent prefixes cannot establish a causal improvement.'],
                generator_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    (a.output/'report.json').write_text(json.dumps(report,indent=2))
    print('FIRST_CONTACT_WINDOW_ANALYSIS',len(rows),report['prefix_only_passing_count'],[(v['case_data'],v['maximum_hand_depth_through_repaired_window_m'],v['complete_trace_maximum_sdk_hand_depth_m']) for v in ranked[:5]],flush=True)


if __name__=='__main__':main()
