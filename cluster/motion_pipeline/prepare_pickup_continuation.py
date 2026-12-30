"""Prepare bounded fresh replays from attributed earlier control hypotheses.

Only command proposals transfer between reference revisions. No old physics
outcome is reused as evidence about the new references, and no training starts.
"""
import argparse,copy,json
from pathlib import Path
from .reference_diagnostics import digest
from .pickup_control_search import proposals

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--candidate',type=Path,required=True)
p.add_argument('--seed-probes',type=Path,nargs='+',required=True)
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
bundle=a.candidate/'bundle.json';doc=json.loads(bundle.read_text());refs=Path(doc['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text())
cases=[];sources=[]
for folder in a.seed_probes:
    file=folder/'report.json';raw=json.loads(file.read_text());assert raw['complete'] and raw['protocol']=='full_trajectory_dynamic_object_pickup_v1'
    eligible=[c for c in raw['cases'] if not c['profile'].get('finger_reference_advance_frames',0) and not c['profile'].get('diagnostic_preload_scale',0.)]
    cases.extend(eligible);sources.append(dict(path=str(file.resolve()),sha256=digest(file),eligible_control_proposals=len(eligible),old_outcomes_not_validation_for_new_references=True))
assert all(any(case['clip']==c['clip'] for case in cases) for c in manifest['clips'])
doc=copy.deepcopy(doc);doc['pickup_probe']=dict(profiles=proposals(cases,manifest,1,8,301232),search_rounds=3,search_seed=301232,
    proposal_sources=sources,initial_assets_sha256=digest(bundle),initial_reference_manifest_sha256=digest(refs/'manifest.json'),training_gate_passed=False)
for j,profile in enumerate(doc['pickup_probe']['profiles']):profile['label']=f'initial_proposal_{j}'
a.output.mkdir(parents=True,exist_ok=False);(a.output/'bundle.json').write_text(json.dumps(doc,indent=2));print('FRESH_PICKUP_CONTINUATION_READY',len(cases),flush=True)
