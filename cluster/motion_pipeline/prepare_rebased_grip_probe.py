"""Express a tested grip's motor preload against the current fitted posture.

Old closure offsets are relative to their old reference, not to the settled
physical fingers. Keep this distinction explicit when changing a reference.
Opposition proposals remain diagnostic until materialized and retested through
the unchanged six-command interface.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['assets','search','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--clip',required=True);a=p.parse_args()
b=json.loads(a.assets.read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());c=next(c for c in manifest['clips'] if c['clip']==a.clip)
search=json.loads((a.search/'report.json').read_text());assert search['complete'] and search['search_complete'];case=next(c for c in search['cases'] if c['clip']==a.clip)
assert case['retained_fraction']>=.95 and case['hand_geometry_screen_passed']
file=a.search/case['data'];assert digest(file)==case['data_sha256']
with np.load(file) as z:command=z['finger_target'].copy()
reference=refs/c['reference'];assert digest(reference)==c['reference_sha256']
with np.load(reference) as z:fingers=z['finger_joint_positions'].copy()
start=c['contact_interval'][0];end=c.get('contact_release_evidence',{}).get('finger_opening_interval_frames',[len(fingers)])[0];assert end>start
base=np.median(fingers[start:end],axis=0);error=command-base;six=[];represented=np.zeros(14)
for side,first in [('left',0),('right',7)]:
 for digit,cols in [('thumb',[first+1,first+2]),('index',[first+3,first+4]),('middle',[first+5,first+6])]:
  sign=(1. if digit=='thumb' else -1.)*(1. if side=='left' else -1.)
  value=float(np.clip(sign*error[cols].mean(),-.24,.24)) if side in c['active_hands'] else 0.;six.append(value);represented[cols]=sign*value
opposition=[float(error[j]) if side in c['active_hands'] else 0. for j,side in [(0,'left'),(7,'right')]]
assert max(abs(v) for v in opposition)<=.45
duration=.35
if c.get('grasp_motion_targets'):
 meta=json.loads(Path(c['grasp_motion_targets']['metadata']).read_text());duration=max(.2,float(meta['closure_duration_s']))
profiles=[]
variants=[('old_static_offset',case['parameters'][:6],[0.,0.],0.,duration),('rebased_six',six,[0.,0.],0.,duration),('rebased_with_opposition',six,opposition,0.,duration),('rebased_weak',[.8*v for v in six],opposition,0.,duration),('rebased_strong',[float(np.clip(1.2*v,-.24,.24)) for v in six],opposition,0.,duration),('rebased_later',six,opposition,.15,duration),('rebased_earlier',six,opposition,-.15,duration),('rebased_slower',six,opposition,0.,duration*1.25)]
for label,values,opp,offset,span in variants:
 controls=values+opp
 profiles.append(dict(label=label,per_clip={v['clip']:controls if v['clip']==a.clip else [0.]*8 for v in manifest['clips']},ramp=True,time_offset_s=offset,ramp_duration_s=span))
out=copy.deepcopy(b);out['pickup_probe']=dict(profiles=profiles,method=__doc__,source_search=str(a.search),source_search_report_sha256=digest(a.search/'report.json'),source_native_data_sha256=digest(file),reference_sha256=digest(reference),preload_projection=dict(six_axis=six,opposition=opposition,unrepresented_coupling_residual_rad=(error-represented-np.eye(14)[0]*opposition[0]-np.eye(14)[7]*opposition[1]).tolist()),production_action_law_changed=False,requires_materialized_opposition_and_fresh_six_axis_retest=True)
a.output.mkdir(parents=True,exist_ok=False);(a.output/'bundle.json').write_text(json.dumps(out,indent=2));print('REBASED_GRIP_PROBE',a.clip,six,opposition,duration)
