"""Re-screen existing native traces without rewriting historical evidence.

This omits dense collision geometry and visual review. It cannot qualify a
motion. It corrects height-only carry summaries using the full audit's support,
contact, endpoint and observed-pose stability criteria.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import RegisteredModel,digest
from .pickup_task_screen import SupportGeometry,task_metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['probe','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data');p.add_argument('--audit',type=Path);a=p.parse_args()
    file=a.probe/'report.json';raw=json.loads(file.read_text());assert raw['complete']
    assets=Path(raw['assets_path']);assert digest(assets)==raw['assets_sha256'];b=json.loads(assets.read_text());refs=Path(b['reference_dir'])
    assert digest(refs/'manifest.json')==raw['reference_manifest_sha256']
    c=next(v for v in json.loads((refs/'manifest.json').read_text())['clips'] if v['clip']==a.clip)
    model=RegisteredModel(refs,c);_,Q,O,names=model.load();geometry=SupportGeometry(model,Q,O,names);cache={}
    cases=[v for v in raw['cases'] if v['clip']==a.clip and (not a.case_data or v['data']==a.case_data)];assert cases
    a.output.mkdir(parents=True,exist_ok=False)
    out=dict(complete=False,accepted=False,training_gate_passed=False,method=__doc__,source_report_sha256=digest(file),source_assets_sha256=digest(assets),reference_manifest_sha256=digest(refs/'manifest.json'),cases=[])
    def save():(a.output/'report.json').write_text(json.dumps(out,indent=2))
    save()
    for case in cases:
        path=a.probe/case['data'];assert digest(path)==case['data_sha256'] and c['reference_sha256']==case['reference_sha256']
        with np.load(path) as z:data={k:z[k].copy() for k in ['time','reference_object','object_pose_wxyz','object_hand_force','object_environment_contact_force']}
        key=(len(data['time']),case['profile'].get('playback_rate',1.))
        if key not in cache:cache[key]=(data['reference_object'].copy(),geometry.mask(data['reference_object']))
        expected,supported=cache[key];np.testing.assert_array_equal(expected,data['reference_object'])
        metrics,passed=task_metrics(data,c,raw['contact_filter_bodies'],supported)
        row=dict(case_data=case['data'],raw_data_sha256=case['data_sha256'],task_screen_passed=passed,metrics=metrics,
                 maximum_native_hand_object_penetration_m=case.get('maximum_native_hand_object_penetration_m'),maximum_native_nonhand_object_penetration_m=case.get('maximum_native_nonhand_object_penetration_m'),legacy_height_numeric_screen=case.get('legacy_height_only_numeric_pickup_screen',case.get('numeric_pickup_screen_only')))
        row['native_contact_screen_passed']=bool(row['maximum_native_hand_object_penetration_m'] is not None and row['maximum_native_nonhand_object_penetration_m'] is not None and row['maximum_native_hand_object_penetration_m']<.003 and row['maximum_native_nonhand_object_penetration_m']<.001)
        if a.audit:
            audit=json.loads(a.audit.read_text());assert audit['case_data']==case['data'] and audit['raw_data_sha256']==case['data_sha256'] and audit['raw_report_sha256']==digest(file)
            assert passed==audit['task_motion_screen_passed']
            for k,v in metrics.items():
                if v is None:assert audit['metrics'][k] is None
                else:np.testing.assert_allclose(v,audit['metrics'][k],atol=1e-12,rtol=0)
            row['independent_full_audit_task_metrics_parity']=True;row['audit_sha256']=digest(a.audit)
        out['cases'].append(row);save()
    out['cases'].sort(key=lambda v:(not v['task_screen_passed'],v['maximum_native_hand_object_penetration_m'] or 0.,v['metrics']['final_position_error_m']))
    out.update(complete=True,task_passes=sum(v['task_screen_passed'] for v in out['cases']),task_and_native_contact_passes=sum(v['task_screen_passed'] and v['native_contact_screen_passed'] for v in out['cases']),legacy_false_but_task_true=sum(v['task_screen_passed'] and not v['legacy_height_numeric_screen'] for v in out['cases']))
    save();print('SUPPORT_AWARE_SCREEN',a.clip,len(cases),out['task_passes'],out['task_and_native_contact_passes'],flush=True)


if __name__=='__main__':main()
