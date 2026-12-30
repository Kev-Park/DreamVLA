"""Materialize paired kinematic seeds after an independently calibrated reference.

This does no fitting and never asserts pickup. It prevents silently mixing an
old object track with a newly calibrated robot/object reference pair.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import RegisteredModel,digest

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
refs=a.candidate/'references';manifest=json.loads((refs/'manifest.json').read_text());source=json.loads((a.candidate/'report.json').read_text());assert source['complete']
a.output.mkdir(parents=True,exist_ok=False)
for c in manifest['clips']:
 folder=a.output/c['clip'];states=folder/'states';states.mkdir(parents=True)
 model=RegisteredModel(refs,c);clock,Q,O,names=model.load();path=states/(c['clip']+'_candidate.npz');np.savez(path,time=clock,qpos=Q,object_pose_wxyz=O,joint_names=np.array(names))
 row=next(v for v in source['clips'] if v['clip']==c['clip'])
 report=dict(complete=True,accepted=False,executable=False,method=__doc__,calibration=c['kinematic_calibration'],
     source_manifest_sha256=digest(refs/'manifest.json'),source_report_sha256=digest(a.candidate/'report.json'),
     clips=[dict(clip=c['clip'],metrics=dict(candidate=row['metrics']['candidate']))],state_sha256=digest(path))
 (folder/'report.json').write_text(json.dumps(report,indent=2))
print('CALIBRATION_ALIGNED_SEEDS',len(manifest['clips']))
