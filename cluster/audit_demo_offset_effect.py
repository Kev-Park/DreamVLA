"""Compare discrete self-crossings before and after saved surface offsets.

This read-only diagnostic does not accept a trajectory or change its geometry.
The crossing test excludes coplanar/shared-vertex cases; CCD is still required.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from repair_demo_rest_surface import intersections

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('destination',type=Path)
p.add_argument('corrections',type=Path,nargs='+')
a=p.parse_args();a.destination.mkdir(parents=True,exist_ok=False);rows=[]
for path in a.corrections:
    digest=hashlib.sha256(path.read_bytes()).hexdigest();z=np.load(path)
    base=z['reference_vertices'];offset=z['offset'];faces=z['faces']
    raw=intersections(base,faces);corrected=intersections(base+offset,faces)
    raw_set={tuple(map(int,x)) for x in raw};corrected_set={tuple(map(int,x)) for x in corrected}
    rows.append(dict(source=str(path),source_sha256=digest,frame=int(z['source_frame']),
        raw_pairs=len(raw),corrected_pairs=len(corrected),removed_pairs=len(raw_set-corrected_set),
        introduced_pairs=len(corrected_set-raw_set),maximum_offset_m=float(np.linalg.norm(offset,axis=1).max()),
        raw_example_faces=raw[:20].tolist(),corrected_example_faces=corrected[:20].tolist()))
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Input changed')
    (a.destination/'offset_effect.json').write_text(json.dumps(dict(rows=rows,
        complete=len(rows)==len(a.corrections),motion_modified=False,
        scope='Discrete non-coplanar self-crossings only; no scene, contact or temporal certificate'),indent=2))
    print('OFFSET_EFFECT',json.dumps(rows[-1]),flush=True)
