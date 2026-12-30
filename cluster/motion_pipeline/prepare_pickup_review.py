"""Pair the unchanged reference control with the closest dynamic pickup trial."""
import argparse,json
from pathlib import Path
from .reference_diagnostics import digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['probe','references','output']:p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args();raw=json.loads((a.probe/'report.json').read_text());assert raw['complete']
manifest=json.loads((a.references/'manifest.json').read_text());a.output.mkdir(parents=True,exist_ok=False)
out=dict(complete=True,cases=[],protocol=raw['protocol'],raw_report=str(a.probe/'report.json'),raw_report_sha256=digest(a.probe/'report.json'),policy_evaluated=False,training_gate_passed=False)
for i,c in enumerate(manifest['clips']):
 trials=[v for v in raw['cases'] if v['clip']==c['clip']]
 baseline=next(v for v in trials if v['profile']['label']=='reference')
 best=min(trials,key=lambda v:v['mean_error_during_lift_m'] if v['mean_error_during_lift_m'] is not None else v['final_object_error_m'])
 for label,case in [('parent',baseline),('candidate',best)]:
  path=a.probe/case['data'];assert digest(path)==case['data_sha256'];name=c['clip']+'_'+label+'.npz';(a.output/name).symlink_to(path.resolve())
  out['cases'].append(dict(clip=c['clip'],label=label,motion=i+1,data=name,data_sha256=digest(path),termination=['reference_end; no policy'],kinematic_calibration=c['kinematic_calibration'],review_note='Free object; native hands/scene; prescribed body',pickup_metrics=case))
(a.output/'report.json').write_text(json.dumps(out,indent=2))
