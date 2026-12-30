"""Diagnostic only: compare tied closure controls with measured joint preload.

No action head or training law changes. Unsupported joint preload and opposition
stay explicitly diagnostic and can never supply production pickup approval.
"""
import argparse,copy,json
from pathlib import Path
from .reference_diagnostics import digest

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--assets',type=Path,required=True)
p.add_argument('--hypotheses',type=Path,nargs='+',required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
doc=json.loads(a.assets.read_text());manifest=json.loads((Path(doc['reference_dir'])/'manifest.json').read_text())
cases=[];sources=[]
for folder in a.hypotheses:
 report=json.loads((folder/'report.json').read_text());assert report['complete']
 sources.append(dict(path=str((folder/'report.json').resolve()),sha256=digest(folder/'report.json')))
 for case in report['cases']:
  path=folder/case['data'];assert digest(path)==case['data_sha256']
  cases.append(dict(case,data=str(path.resolve())))
assert len({c['clip'] for c in cases})==len(cases)
bank=a.output/'bank';bank.mkdir();(bank/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,sources=sources),indent=2))
profiles=[]
for label,preload,six,opposition in [('zero',0.,False,False),('six_only',0.,True,False),('six_plus_opposition',0.,True,True),('joint_preload_050',.5,False,False),('joint_preload_080',.8,False,False),('joint_preload_100',1.,False,False),('joint_preload_120',1.2,False,False),('six_half_preload',.5,True,False)]:
 params={}
 for clip in manifest['clips']:
  case=next((c for c in cases if c['clip']==clip['clip']),None)
  values=list(case['parameters']) if case else [0.]*8
  if not six:values[:6]=[0.]*6
  values[6:]=case.get('unrepresented_opposition_preload_rad',[0.,0.]) if case and opposition else [0.,0.]
  params[clip['clip']]=values
 profiles.append(dict(label=label,per_clip=params,ramp=True,time_offset_s=0.,ramp_duration_s=.35,diagnostic_preload_scale=preload))
new=copy.deepcopy(doc);new['pickup_probe']=dict(profiles=profiles,search_rounds=1,diagnostic_preload_hypotheses=str(bank.resolve()),purpose=__doc__,source_assets_sha256=digest(a.assets),training_gate_passed=False)
(a.output/'bundle.json').write_text(json.dumps(new,indent=2));print('DIAGNOSTIC_CONTROL_BASIS_TEST_READY',len(cases))
