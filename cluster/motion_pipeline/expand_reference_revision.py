"""Pad an attributed partial revision with exact unchanged parent clips.

No fitting or approval. Each changed clip's paired parent must equal the given
full parent in every saved state array; every other reference stays byte-identical.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest,RegisteredModel

p=argparse.ArgumentParser(description=__doc__)
for k in ['revision','parent','output']:p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args();r=json.loads((a.revision/'report.json').read_text());old=json.loads((a.parent/'report.json').read_text());assert r['complete'] and old['complete']
manifest=json.loads((a.revision/'references/manifest.json').read_text());before=json.loads((a.parent/'references/manifest.json').read_text());changed={c['clip'] for c in r['clips']}
assert {c['clip'] for c in manifest['clips']}=={c['clip'] for c in before['clips']}
a.output.mkdir(parents=True,exist_ok=False);refs=a.output/'references';states=a.output/'states';refs.mkdir();states.mkdir();rows=[];cases=[]
for c in manifest['clips']:
 name=c['clip'];prior=next(v for v in before['clips'] if v['clip']==name);file=a.revision/'references'/c['reference'];assert digest(file)==c['reference_sha256']
 parent=a.parent/'states'/(name+'_candidate.npz')
 if name in changed:
  paired=a.revision/'states'/(name+'_parent.npz');candidate=a.revision/'states'/(name+'_candidate.npz')
  with np.load(paired) as x,np.load(parent) as y:
   for key in ['time','qpos','object_pose_wxyz','joint_names']:np.testing.assert_array_equal(x[key],y[key])
  row=copy.deepcopy(next(v for v in r['clips'] if v['clip']==name))
 else:
  assert c['reference_sha256']==prior['reference_sha256'],'Unreported reference change'
  candidate=parent;row=copy.deepcopy(next(v for v in old['clips'] if v['clip']==name));row['metrics']['parent']=copy.deepcopy(row['metrics']['candidate'])
 model=RegisteredModel(a.revision/'references',c);clock,Q,O,names=model.load()
 with np.load(candidate) as z:
  for key,value in [('time',clock),('qpos',Q),('object_pose_wxyz',O),('joint_names',names)]:np.testing.assert_array_equal(z[key],value)
 (refs/c['reference']).symlink_to(file.resolve());rows.append(row)
 for label,path in [('parent',parent),('candidate',candidate)]:
  target=states/(name+'_'+label+'.npz');target.symlink_to(path.resolve());cases.append(dict(clip=name,label=label,motion=int(name[-2:]),data=target.name,data_sha256=digest(path),kinematic_calibration=c['kinematic_calibration'],termination=['Unapproved reference revision']))
(refs/'manifest.json').write_bytes((a.revision/'references/manifest.json').read_bytes())
report=dict(complete=True,accepted=False,executable=False,training_gate_passed=False,method=__doc__,clips=rows,partial_revision=str(a.revision.resolve()),partial_report_sha256=digest(a.revision/'report.json'),full_parent_report_sha256=digest(a.parent/'report.json'))
(a.output/'report.json').write_text(json.dumps(report,indent=2));(states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2))
bundle=json.loads((a.revision/'bundle.json').read_text());bundle['reference_dir']=str(refs.resolve());(a.output/'bundle.json').write_text(json.dumps(bundle,indent=2));print('REFERENCE_REVISION_EXPANDED',sorted(changed))
