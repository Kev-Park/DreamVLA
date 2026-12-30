"""Prepare a gravity-only destination-support test, never a pickup demonstration."""
import argparse,json
from pathlib import Path
from .reference_diagnostics import digest
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--assets',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
d=json.loads(a.assets.read_text());d['support_probe']=dict(pose='reference_end',lift_z_m=.08,duration_s=1.2,
    purpose='Independent destination support. Objects are placed once above final reference poses and left under gravity; robot moved away. Interpret table support only for clips whose final task places the object on the table. This is not pickup.',
    parent_assets=str(a.assets.resolve()),parent_assets_sha256=digest(a.assets))
(a.output/'bundle.json').write_text(json.dumps(d,indent=2))
