"""Rebase a screened static hold into a physical grip and six-axis control seed.

Keep diagnostic controls in provenance. Opposition already in the measured
physical pose is not added twice. This is an isolated grip hypothesis, never
full-motion or training approval.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import RegisteredModel,digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['search','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--clip',required=True);a=p.parse_args();raw=json.loads((a.search/'report.json').read_text());assert raw['complete'] and raw['search_complete']
case=next(c for c in raw['cases'] if c['clip']==a.clip);assert case['retained_fraction']>=.95 and case['maximum_object_drop_m']<.01 and case['hand_geometry_screen_passed']
asset=Path(raw['assets_path']);assert digest(asset)==raw['assets_sha256'];bundle=json.loads(asset.read_text());refs=Path(bundle['reference_dir']);c=next(c for c in json.loads((refs/'manifest.json').read_text())['clips'] if c['clip']==a.clip);model=RegisteredModel(refs,c)
file=a.search/case['data'];assert digest(file)==case['data_sha256']
with np.load(file) as z:
 names=z['joint_names'].tolist();q=z['qpos'][-1].copy();q[36:]=np.median(z['qpos'][-10:,36:],axis=0);obj=z['object_pose_wxyz'][-1].copy();target=z['finger_target'].copy()
model.pose(q,obj,names);gaps={s:{d:model.gaps(model.hands[s][d])['gap_m'] for d in ['thumb','index','middle','palm']} for s in c['active_hands']};digits={s:[d for d,v in row.items() if abs(v)<=.003] for s,row in gaps.items()};assert all(digits.values()) and all(min(row.values())>=-.003 for row in gaps.values())
preload=target-q[36:];six=[]
for side,base in [('left',0),('right',7)]:
 for digit,columns in [('thumb',[base+1,base+2]),('index',[base+3,base+4]),('middle',[base+5,base+6])]:
  sign=(1. if digit=='thumb' else -1.)*(1. if side=='left' else -1.);six.append(float(np.clip(sign*preload[columns].mean(),-.24,.24)) if side in c['active_hands'] else 0.)
a.output.mkdir(parents=True,exist_ok=False);out=a.output/(a.clip+'_physical_static_grip.npz');np.savez(out,time=np.arange(10)*.005,qpos=np.tile(q,(10,1)),object_pose_wxyz=np.tile(obj,(10,1)),finger_target=target,joint_names=np.array(names))
entry=dict(clip=a.clip,data=str(out.resolve()),data_sha256=digest(out),parameters=six+[0.,0.],required_contact_digits=digits,geometry=dict(valid=True,scope='Physical static pose hand/object geometry; full-scene motion unvalidated'),unrepresented_opposition_preload_rad=[float(preload[0]),float(preload[7])],source_static_case=case,contact_gaps_m=gaps)
report=dict(complete=True,accepted=False,training_gate_passed=False,method=__doc__,cases=[entry],source_static_report_sha256=digest(a.search/'report.json'),source_static_data_sha256=digest(file),source_assets_sha256=digest(asset),physical_posture_contains_source_opposition=True,six_axis_seed_is_new_hypothesis=True,requires_six_axis_native_retest=True)
(a.output/'report.json').write_text(json.dumps(report,indent=2));print('STATIC_PHYSICAL_GRIP_BANKED',a.clip,six,gaps)
