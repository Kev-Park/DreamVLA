"""Stage a geometric grip hypothesis for isolated native hold screening.

The selected clip is a constant pose/object fixture, not a reconstructed motion.
It can never substitute for a full approach/pickup/release validation.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['assets','grasp','output']:p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args();b=json.loads(a.assets.read_text());src=Path(b['reference_dir']);manifest=json.loads((src/'manifest.json').read_text());bank=json.loads((a.grasp/'report.json').read_text());assert bank['complete'] and len(bank['cases'])==1
case=bank['cases'][0];assert case['geometry']['valid'];file=Path(case['data']);assert digest(file)==case['data_sha256']
with np.load(file) as z:Q=z['qpos'][-1].copy();O=z['object_pose_wxyz'][-1].copy();names=z['joint_names'].tolist()
a.output.mkdir(parents=True,exist_ok=False);refs=a.output/'references';refs.mkdir();new=copy.deepcopy(manifest);proposals=[]
for c in new['clips']:
 source=src/c['reference'];target=refs/c['reference']
 proposals.append(dict(clip=c['clip'],parameters=case['parameters'] if c['clip']==case['clip'] else [0.]*8))
 if c['clip']!=case['clip']:target.symlink_to(source.resolve());continue
 with np.load(source) as z:data={k:z[k].copy() for k in z.files}
 assert names==data['body_joint_names'].tolist()+data['finger_joint_names'].tolist();n=len(data['time'])
 data.update(root_pose_wxyz=np.tile(Q[:7],(n,1)),body_joint_positions=np.tile(Q[7:36],(n,1)),finger_joint_positions=np.tile(Q[36:],(n,1)),object_pose_wxyz=np.tile(O,(n,1)))
 np.savez(target,**data);c['reference_sha256']=digest(target);c['static_grasp_hypothesis']=dict(source_bank_sha256=digest(a.grasp/'report.json'),source_data_sha256=digest(file),scope='Constant isolated grip fixture; no motion or training approval')
new.update(status='Static isolated grip screening only',training_started=False);(refs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(refs.resolve());b.pop('grasp_search_geometry',None);b.pop('grasp_force_prior',None);b['grasp_control_proposals']=proposals;b['static_fixture_provenance']=dict(method=__doc__,source_assets_sha256=digest(a.assets),source_bank_sha256=digest(a.grasp/'report.json'),screen_clip=case['clip'])
(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,method=__doc__,source_bank_sha256=digest(a.grasp/'report.json')),indent=2));print('STATIC_GRIP_FIXTURE_READY',case['clip'])
