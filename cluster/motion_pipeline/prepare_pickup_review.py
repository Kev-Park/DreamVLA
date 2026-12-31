"""Pair the best complete parent/candidate trials with their exact references."""
import argparse,json
from pathlib import Path
from .reference_diagnostics import digest
from .pickup_control_search import cost

p=argparse.ArgumentParser(description=__doc__)
for k in ['probe','references','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--parent-probe',type=Path)
p.add_argument('--clips',type=int,nargs='+')
p.add_argument('--case-data',help='Exact candidate raw-state file for a single selected clip; avoids substituting a lower-cost but failed mechanical trial')
p.add_argument('--parent-case-data',help='Exact parent raw-state file for the same controlled comparison')
a=p.parse_args();raw=json.loads((a.probe/'report.json').read_text());assert raw['complete']
parent=json.loads((a.parent_probe/'report.json').read_text()) if a.parent_probe else raw;assert parent['complete']
manifest=json.loads((a.references/'manifest.json').read_text());a.output.mkdir(parents=True,exist_ok=False)
assert digest(a.references/'manifest.json')==raw['reference_manifest_sha256'],'Review calibration must come from the candidate exact reference manifest'
out=dict(complete=True,cases=[],protocol=raw['protocol'],raw_report=str(a.probe/'report.json'),raw_report_sha256=digest(a.probe/'report.json'),policy_evaluated=False,training_gate_passed=False)
out['parent_report']=str((a.parent_probe or a.probe)/'report.json');out['parent_report_sha256']=digest(out['parent_report'])
for i,c in enumerate(manifest['clips']):
 if a.clips and i+1 not in a.clips:continue
 trials=[v for v in raw['cases'] if v['clip']==c['clip']]
 baseline=min([v for v in parent['cases'] if v['clip']==c['clip']],key=cost)
 if a.parent_case_data:
  assert a.clips and len(a.clips)==1
  baseline,=[v for v in parent['cases'] if v['clip']==c['clip'] and v['data']==a.parent_case_data]
 if a.case_data:
  assert a.clips and len(a.clips)==1
  trials=[v for v in trials if v['data']==a.case_data];assert len(trials)==1
 best=min(trials,key=cost)
 for label,case in [('parent',baseline),('candidate',best)]:
  source=(a.parent_probe or a.probe) if label=='parent' else a.probe
  receipt=parent if label=='parent' else raw
  asset_file=Path(receipt['assets_path']);assert digest(asset_file)==receipt['assets_sha256']
  reference_dir=Path(json.loads(asset_file.read_text())['reference_dir'])
  assert digest(reference_dir/'manifest.json')==receipt['reference_manifest_sha256']
  path=source/case['data'];assert digest(path)==case['data_sha256'];name=c['clip']+'_'+label+'.npz';(a.output/name).symlink_to(path.resolve())
  out['cases'].append(dict(clip=c['clip'],label=label,motion=i+1,data=name,data_sha256=digest(path),reference_dir=str(reference_dir),reference_manifest_sha256=digest(reference_dir/'manifest.json'),termination=['reference_end; no policy'],kinematic_calibration=c['kinematic_calibration'],review_note='Free object; native hands/scene; prescribed body',pickup_metrics=case))
  out['cases'][-1]['source_time_scale']=case['profile'].get('playback_rate',1.)
  if receipt.get('diagnostic_body_feedback'):
   out['cases'][-1]['review_note']='Offline object-feedback arm synthesis; not a fixed-reference feasibility witness. Freeze commands and revalidate without feedback.'
  if receipt.get('diagnostic_finger_feedback'):
   out['cases'][-1]['review_note']='Offline measured-contact finger motor synthesis; not a fixed-reference feasibility witness. Freeze commands and revalidate without feedback.'
   out['cases'][-1]['diagnostic_finger_feedback']=receipt['diagnostic_finger_feedback']
  if receipt.get('diagnostic_body_velocity_target'):
   out['cases'][-1]['review_note']='Replay-servo body velocity-target diagnostic only; cannot qualify a training reference.'
   out['cases'][-1]['diagnostic_body_velocity_target']=receipt['diagnostic_body_velocity_target']
  if receipt.get('prescribed_body_constraint_diagnostic'):
   out['cases'][-1]['review_note']='Body-constraint diagnostic; dynamic fingers/free object. Not qualified for training or free-body execution.'
   out['cases'][-1]['body_constraint_diagnostic']=receipt['prescribed_body_constraint_diagnostic']
(a.output/'report.json').write_text(json.dumps(out,indent=2))
