"""Bounded edge-triangle correction using the independent IPC predicate.

No pose or collision exclusions change. Independent endpoint, scene and temporal
audits remain mandatory. Additional surface displacement is limited to 1 mm.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
import ipctk
p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
d=dict(np.load(a.source));original=d['reference_vertices'].astype(float)+d['offset'];v=original.copy();faces=d['faces'].astype(np.int32)
edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0).astype(np.int32)
ipctk.set_num_threads(1);history=[]
a.destination.mkdir(parents=True,exist_ok=False)
for iteration in range(20):
    broad=ipctk.HashGrid();broad.build(v,edges,faces);hits=[]
    for c in broad.detect_edge_face_candidates():
        edge=edges[c.edge_id];face=faces[c.face_id]
        if np.intersect1d(edge,face).size:continue
        if ipctk.is_edge_intersecting_triangle(*v[edge],*v[face]):hits.append((int(c.edge_id),int(c.face_id)))
    history.append(dict(iteration=iteration,intersections=len(hits)));print('ROBUST_CROSSINGS',int(d['source_frame']),history[-1],flush=True)
    if not hits:break
    for ei,fi in hits:
        edge=edges[ei];face=faces[fi];normal=np.cross(v[face[1]]-v[face[0]],v[face[2]]-v[face[0]]);length=np.linalg.norm(normal)
        if length<1e-14:raise ValueError('Degenerate triangle requires topology review')
        normal/=length;distance=(v[edge]-v[face[0]])@normal
        plus=2e-6-distance.min();minus=-2e-6-distance.max();shift=plus if abs(plus)<abs(minus) else minus
        v[edge]+=shift*normal
    if np.linalg.norm(v-original,axis=-1).max()>.001:
        (a.destination/'failure.json').write_text(json.dumps(dict(history=history,maximum_change_m=float(np.linalg.norm(v-original,axis=-1).max()),accepted=False),indent=2))
        raise ValueError('Robust correction exceeds unchanged 1 mm additional displacement bound')
else:raise ValueError('Robust local correction did not converge')
if np.linalg.norm(v-d['reference_vertices'],axis=-1).max()>.02:raise ValueError('Total correction exceeds 20 mm')
d['offset']=v-d['reference_vertices'];np.savez(a.destination/'surface_corrective.npz',**d)
(a.destination/'robust_repair_receipt.json').write_text(json.dumps(dict(candidate_only=True,source=str(a.source.resolve()),frame=int(d['source_frame']),history=history,maximum_change_m=float(np.linalg.norm(v-original,axis=-1).max()),pose_unchanged=True,independent_scene_and_temporal_audits_required=True),indent=2))
