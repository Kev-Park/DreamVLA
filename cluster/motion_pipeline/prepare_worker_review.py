"""Bind paired kinematic review states to each worker's exact parent metadata."""
import argparse,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--workers',type=Path,nargs='+',required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
result=dict(complete=True,protocol='paired_robot_reference_refinement_v1',cases=[],policy_evaluated=False,training_gate_passed=False,workers=[])
seen=set()
for worker in a.workers:
 report=worker/'report.json';d=json.loads(report.read_text());assert d['complete']
 supported=bool(d.get('supported_grasp_fit'))
 if not supported:assert d['comparison_parent']=='initialization candidate'
 clip=d['clips'][0]['clip'];assert clip not in seen;seen.add(clip)
 if supported:
  # The recorded parent is the worker's pre-optimization physical seed, after
  # its explicit target restoration/end extension. Both states use the same
  # output clock and calibration; the older arm worker is failure provenance.
  source=worker/'states'/(clip+'_parent.npz');parent_refs=worker/'references'
  with np.load(source) as x,np.load(worker/'states'/(clip+'_candidate.npz')) as y:
   for k in ['time','object_pose_wxyz','joint_names']:np.testing.assert_array_equal(x[k],y[k])
 else:
  source=Path(d['initialization']['path']);assert digest(source)==d['initialization']['sha256']
  parent_refs=source.parent.parent/'references'
 assert (parent_refs/'manifest.json').is_file()
 for label,refs in [('parent',parent_refs),('candidate',worker/'references')]:
  data=worker/'states'/(clip+'_'+label+'.npz');assert data.is_file()
  with np.load(data) as z:
   assert np.isfinite(z['qpos']).all() and np.isfinite(z['object_pose_wxyz']).all()
   clock=z['time'];frames=len(clock);duration=float(clock[-1])
  if label=='parent':
   with np.load(data) as x,np.load(source) as y:
    for k in ['time','qpos','object_pose_wxyz','joint_names']:np.testing.assert_array_equal(x[k],y[k])
  manifest=json.loads((refs/'manifest.json').read_text());c=next(c for c in manifest['clips'] if c['clip']==clip)
  assert digest(refs/c['reference'])==c['reference_sha256']
  name=clip+'_'+label+'.npz';(a.output/name).symlink_to(data.resolve())
  result['cases'].append(dict(clip=clip,label=label,motion=int(clip[-2:]),data=name,data_sha256=digest(data),frames=frames,duration_s=duration,reference_dir=str(refs.resolve()),reference_manifest_sha256=digest(refs/'manifest.json'),kinematic_calibration=d.get('calibration',c['kinematic_calibration']),termination=['Reference end; kinematic candidate only'],geometry_metrics=d['clips'][0]['metrics'][label],review_note='Animated reference object; no physical pickup or training approval'))
  if supported:result['cases'][-1]['parent_scope']='Recorded physical seed after attributed target restoration and supported-ending padding; older arm worker is escalation provenance only'
 result['workers'].append(dict(path=str(worker.resolve()),report_sha256=digest(report)))
(a.output/'report.json').write_text(json.dumps(result,indent=2));print('PAIRED_WORKER_REVIEW_READY',sorted(seen))
