"""Compose exact qualified references; fail closed without six reviewed pickups.

The specification selects already measured trials and authored visual reviews.
This utility creates no behavior assessment and does not submit training. Source
references remain linked, assets retain their hashes, and the training gate is
run against the resulting canonical bundle before it is declared qualified.
"""
import argparse
import copy
import json
from pathlib import Path
from .reference_diagnostics import digest
from .pickup_training_gate import validate


def checked_file(value):
    path=Path(value).expanduser().resolve()
    assert path.is_file(),str(path)
    return dict(path=str(path),sha256=digest(path))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    rows=json.loads(args.spec.read_text())['clips']
    assert len(rows)==6 and {r['clip'] for r in rows}=={f'clip{i:02}' for i in range(1,7)}
    inputs=[]
    for row in sorted(rows,key=lambda r:r['clip']):
        probe_path=Path(row['probe']).expanduser().resolve()/'report.json'
        probe=json.loads(probe_path.read_text())
        assert probe['complete']
        case,=[c for c in probe['cases'] if c['clip']==row['clip'] and c['data']==row['case_data']]
        raw=checked_file(probe_path.parent/case['data'])
        assert raw['sha256']==case['data_sha256'] and case['profile']['parameters']==[0.]*8
        source_assets=Path(probe['assets_path'])
        assert digest(source_assets)==probe['assets_sha256']
        source_bundle=json.loads(source_assets.read_text())
        source_refs=Path(source_bundle['reference_dir'])
        source_manifest=json.loads((source_refs/'manifest.json').read_text())
        assert digest(source_refs/'manifest.json')==probe['reference_manifest_sha256']
        clip=copy.deepcopy(next(c for c in source_manifest['clips'] if c['clip']==row['clip']))
        reference=checked_file(source_refs/clip['reference'])
        assert reference['sha256']==clip['reference_sha256']==case['reference_sha256']
        asset=copy.deepcopy(next(c for c in source_bundle['clips'] if c['clip']==row['clip']))
        for field in ['object','room']:assert digest(asset[field])==case[field+'_asset_sha256']
        evidence={key:checked_file(row[key]) for key in ['mechanical_audit','visual_assessment','review_video','three_time_sheet','render_receipt']}
        audit=json.loads(Path(evidence['mechanical_audit']['path']).read_text())
        assert audit['mechanical_screen_passed'] and audit['task_motion_screen_passed']
        review=json.loads(Path(evidence['visual_assessment']['path']).read_text())
        assert review['visual_review_complete'] and review['raw_data_sha256']==raw['sha256']
        proof=dict(clip=row['clip'],case_data=case['data'],reference_sha256=reference['sha256'],raw_data_sha256=raw['sha256'],probe_report=checked_file(probe_path),**evidence)
        inputs.append((clip,asset,reference,proof,source_manifest,source_bundle))
    args.output.mkdir(parents=True,exist_ok=False)
    refs=args.output/'references';refs.mkdir()
    clips=[]
    for clip,asset,reference,proof,_,_ in inputs:
        clip['reference']=clip['clip']+'.npz'
        (refs/clip['reference']).symlink_to(reference['path'])
        clips.append(clip)
    manifest=copy.deepcopy(inputs[0][4])
    manifest.update(clips=clips,status='Six asset-bound physical pickup witnesses with visual evidence; no free-body balance or policy-success claim',training_started=False)
    (refs/'manifest.json').write_text(json.dumps(manifest,indent=2))
    proof_file=args.output/'full_pickup_validation.json'
    proof_file.write_text(json.dumps(dict(schema='six_full_pickup_witnesses_v1',clips=[item[3] for item in inputs],spec_sha256=digest(args.spec),scope='Ideal prescribed-body tracking with dynamic fingers and free objects'),indent=2))
    bundle=copy.deepcopy(inputs[0][5])
    bundle.update(reference_dir=str(refs.resolve()),clips=[item[1] for item in inputs],source_manifest_sha256=digest(refs/'manifest.json'),full_pickup_validation=checked_file(proof_file),physics_validated=False)
    bundle['pickup_probe']=dict(profiles=[dict(label='qualified_reference_repeat'+str(i),parameters=[0.]*8,ramp=False,playback_rate=1.) for i in range(8)])
    bundle_file=args.output/'bundle.json';bundle_file.write_text(json.dumps(bundle,indent=2))
    result=validate(bundle_file)
    bundle['physics_validated']=True;bundle_file.write_text(json.dumps(bundle,indent=2))
    (args.output/'report.json').write_text(json.dumps(dict(complete=True,training_started=False,training_gate_passed=True,validation=result),indent=2))
    print('SIX_PICKUP_BUNDLE_QUALIFIED',str(bundle_file),flush=True)


if __name__=='__main__':main()
