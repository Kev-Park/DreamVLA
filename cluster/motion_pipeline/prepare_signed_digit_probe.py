"""Probe a signed single-digit correction without changing the source preload.

The sign comes from the measured contact-distance Jacobian, not a generic
assumption that opening clears an intersecting wrapped finger. Preserve the
source profile's preload, clock, motion and physics. Slot four is the unchanged
positive control. Every result remains unapproved until a full native audit.
"""
import argparse, copy, json
from pathlib import Path
from .reference_diagnostics import digest

p=argparse.ArgumentParser(description=__doc__)
for k in ['assets','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--clip',required=True)
p.add_argument('--profile',type=int,required=True)
p.add_argument('--axis',type=int,choices=range(6),required=True)
p.add_argument('--sign',type=int,choices=[-1,1],required=True)
a=p.parse_args()
b=json.loads(a.assets.read_text());source=copy.deepcopy(b['pickup_probe']['profiles'][a.profile])
assert all(abs(x)<1e-12 for x in source['per_clip'][a.clip]),'Use a zero-residual source control'
profiles=[]
for v in [.04,.08,.12,.16,0.,.20,.24,-.08]:
    q=copy.deepcopy(source);q['label']='signed_digit_'+str(a.sign*v)
    q['per_clip'][a.clip][a.axis]=a.sign*v;profiles.append(q)
b['pickup_probe']['profiles']=profiles
evidence=dict(method=__doc__,source_assets_sha256=digest(a.assets),source_profile=a.profile,
              clip=a.clip,axis=a.axis,sign=a.sign,profiles=profiles,training_gate_passed=False)
a.output.mkdir(parents=True,exist_ok=False)
(a.output/'bundle.json').write_text(json.dumps(b,indent=2))
(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,evidence=evidence),indent=2))
