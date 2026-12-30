"""Prepare an attributed full-trajectory diagnostic, preserving physics assets."""
import argparse,copy,json
from pathlib import Path
from .reference_diagnostics import digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['assets','search','output']:p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
doc=json.loads(a.assets.read_text());raw=json.loads((a.search/'report.json').read_text());assert raw['complete']
best={c['clip']:(c.get('parameters') or c['profile_rad'])[:8] for c in raw['cases']}
profiles=[dict(label='reference',parameters=[0.]*8),dict(label='uniform_closure_020',parameters=[.20]*6+[0.,0.],ramp=True,time_offset_s=.15,ramp_duration_s=.3)]
for scale,offset,duration in [(1.,.15,.3),(.8,.15,.3),(1.15,.15,.3),(1.,0.,.3),(1.,.3,.3),(1.,-.25,.65)]:
 values={clip:[max(-.24,min(.24,v*scale)) if j<6 else v for j,v in enumerate(params)] for clip,params in best.items()}
 profiles.append(dict(label=f'digit_seed_scale{scale}_time{offset}_duration{duration}',per_clip=values,ramp=True,time_offset_s=offset,ramp_duration_s=duration))
manifest=json.loads((Path(doc['reference_dir'])/'manifest.json').read_text())
for profile in profiles:
 masked={}
 for clip in manifest['clips']:
  values=list(profile.get('per_clip',{}).get(clip['clip'],profile.get('parameters',[0.]*8)))
  for side,first,opposition in [('left',0,6),('right',3,7)]:
   if side not in clip['active_hands']:values[first:first+3]=[0.]*3;values[opposition]=0.
  masked[clip['clip']]=values
 profile['per_clip']=masked
new=copy.deepcopy(doc);new['pickup_probe']=dict(profiles=profiles,parent_assets=str(a.assets.resolve()),parent_assets_sha256=digest(a.assets),
 parent_search=str(a.search.resolve()),parent_search_sha256=digest(a.search/'report.json'),production_changed=False)
(a.output/'bundle.json').write_text(json.dumps(new,indent=2));print('PICKUP_PROBE_READY',len(profiles))
