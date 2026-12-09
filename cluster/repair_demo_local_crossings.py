"""Bounded local surface candidate; preserves skeleton and all pose parameters.

Exact triangle crossings drive tiny separating translations. This is only a
single-frame diagnostic candidate; independent scene/contact audits are required.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from repair_demo_rest_surface import intersections, separation

p=argparse.ArgumentParser()
p.add_argument('source',type=Path)
p.add_argument('destination',type=Path)
a=p.parse_args()
d=dict(np.load(a.source));v=d['reference_vertices']+d['offset'];original=v.copy();faces=d['faces']
a.destination.mkdir(parents=True,exist_ok=False)
history=[]
for iteration in range(100):
    pairs=intersections(v,faces)
    history.append(dict(iteration=iteration,crossings=len(pairs)))
    if not len(pairs):break
    shift=np.zeros_like(v,dtype=np.float64);count=np.zeros(len(v))
    for first,second in pairs:
        delta=separation(v[faces[first]],v[faces[second]])
        shift[faces[first]]+=delta*.55;shift[faces[second]]-=delta*.55
        count[faces[first]]+=1;count[faces[second]]+=1
    v=v+shift/np.maximum(count,1)[:,None]
    if np.linalg.norm(v-original,axis=1).max()>.001:
        (a.destination/'repair_failure.json').write_text(json.dumps(dict(
            source=str(a.source.resolve()),frame=int(d['source_frame']),
            reason='Local repair exceeds unchanged 1 mm bound',history=history,
            attempted_maximum_change_m=float(np.linalg.norm(v-original,axis=1).max()),
            accepted=False,candidate_saved=False),indent=2))
        raise RuntimeError('Local repair exceeds 1 mm bound; no candidate saved')
else:
    (a.destination/'repair_failure.json').write_text(json.dumps(dict(
        source=str(a.source.resolve()),frame=int(d['source_frame']),
        reason='Local repair did not converge',history=history,
        accepted=False,candidate_saved=False),indent=2))
    raise RuntimeError('Local repair did not converge; no candidate saved')
d['offset']=v-d['reference_vertices']
np.savez(a.destination/'surface_corrective.npz',**d)
report=dict(source=str(a.source.resolve()),candidate_only=True,frame=int(d['source_frame']),
            history=history,maximum_change_m=float(np.linalg.norm(v-original,axis=1).max()),
            vertices_changed=int(np.count_nonzero(np.linalg.norm(v-original,axis=1)>0)),
            pose_parameters_unchanged=True,requires_independent_scene_contact_and_temporal_audit=True)
(a.destination/'local_repair_receipt.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
