"""Repeat one attributed control proposal with immutable reference/physics data."""
import argparse,copy,json
from pathlib import Path
from .reference_diagnostics import digest
p=argparse.ArgumentParser(description=__doc__)
for k in ['assets','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--profile',type=int,required=True);p.add_argument('--count',type=int,default=32);a=p.parse_args();assert 1<=a.count<=32
b=json.loads(a.assets.read_text());profile=copy.deepcopy(b['pickup_probe']['profiles'][a.profile]);b['pickup_probe']['profiles']=[dict(copy.deepcopy(profile),label='selected_repeat'+str(i)) for i in range(a.count)]
a.output.mkdir(parents=True,exist_ok=False);(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,source_assets_sha256=digest(a.assets),source_profile=a.profile,repeats=a.count,reference_and_physics_unchanged=True),indent=2))
