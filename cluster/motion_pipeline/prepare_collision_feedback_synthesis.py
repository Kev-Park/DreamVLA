"""Build an explicitly unqualified, clip-scoped geometry-projection diagnostic.

Baseline and two bounded projection margins use the identical stored reference.
No motor-bank proposals or object pose writes are installed. A selected body
trajectory must be frozen, rendered/audited and replayed without feedback.
"""
import argparse,copy,json
from pathlib import Path
from .reference_diagnostics import digest
p=argparse.ArgumentParser(description=__doc__)
for k in ['assets','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--clip',required=True);a=p.parse_args()
b=json.loads(a.assets.read_text());m=json.loads((Path(b['reference_dir'])/'manifest.json').read_text());assert a.clip in [c['clip'] for c in m['clips']]
assert len(b['pickup_probe']['profiles'])==32,'Retain the source repeat layout for prefix comparison'
profiles=copy.deepcopy(b['pickup_probe']['profiles'])
# Preserve the original 192-scene layout. Two diagnostic slots use bounded
# margins; all other repeats remain unchanged baselines, including old witnesses.
for i,profile in enumerate(profiles):
 margin={1:.001,22:.0025}.get(i,0.)
 profile.update(label='offline_geometry_projection_'+str(margin)+'_slot'+str(i),per_clip_collision_projection_margin_m={a.clip:margin})
b['pickup_probe']=dict(profiles=profiles,search_rounds=1)
a.output.mkdir(parents=True,exist_ok=False);(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,method=__doc__,clip=a.clip,source_assets_sha256=digest(a.assets),requires_frozen_fixed_reference_native_replay=True),indent=2))
