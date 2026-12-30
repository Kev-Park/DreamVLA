"""Combine bounded offline arm synthesis with already tested finger proposals."""
import argparse,copy,json
from pathlib import Path
from .reference_diagnostics import digest
p=argparse.ArgumentParser(description=__doc__)
for k in ['assets','output']:p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args();b=json.loads(a.assets.read_text());old=b['pickup_probe']['profiles'];assert len(old)==32
profiles=[]
for gain in [0.,.2,.4,.6,.75,.85,.9,.95]:
    for n in [0,15,29,23]:
        v=copy.deepcopy(old[n]);v.update(label=f'offline_body_g{gain}_hand{n}',diagnostic_body_feedback_gain=gain);profiles.append(v)
b['pickup_probe']['profiles']=profiles
a.output.mkdir(parents=True,exist_ok=False);(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,source_assets_sha256=digest(a.assets),method=__doc__,requires_materialized_fixed_reference_replay=True),indent=2))
