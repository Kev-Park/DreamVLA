"""Add 0.1 mm local clearance to a diagnosed pair of skin edges.

Skeleton, poses and scene are unchanged. This is a candidate only and requires
independent self, scene and continuous collision checks.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def closest(p,q):
    u=p[1]-p[0];v=q[1]-q[0];w=p[0]-q[0]
    uu=u@u;vv=v@v;uv=u@v
    if min(uu,vv)<1e-16:raise ValueError('Degenerate edge')
    candidates=[]
    matrix=np.array([[uu,-uv],[-uv,vv]])
    if np.linalg.det(matrix)>1e-12*uu*vv:
        s,t=np.linalg.solve(matrix,[-u@w,v@w])
        if 0<=s<=1 and 0<=t<=1:candidates.append((s,t))
    for s in [0.,1.]:candidates.append((s,float(np.clip((w+s*u)@v/vv,0,1))))
    for t in [0.,1.]:candidates.append((float(np.clip((t*v-w)@u/uu,0,1)),t))
    s,t=min(candidates,key=lambda x:np.linalg.norm(w+x[0]*u-x[1]*v))
    return p[0]+s*u,q[0]+t*v

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--edges',nargs=4,type=int,required=True);a=p.parse_args()
    d=dict(np.load(a.source));base=d['reference_vertices'];v=base.astype(float)+d['offset'];original=v.copy();ids=np.array(a.edges)
    if len(set(ids))!=4 or ids.min()<0 or ids.max()>=len(v):raise ValueError('Invalid edge vertices')
    p0,q0=closest(v[ids[:2]],v[ids[2:]]);delta=p0-q0;before=float(np.linalg.norm(delta))
    if before<1e-10:raise ValueError('Coincident edges require a separately justified separating direction')
    distance=max(0.,.0001-before);shift=.5*distance*delta/before
    v[ids[:2]]+=shift;v[ids[2:]]-=shift
    p1,q1=closest(v[ids[:2]],v[ids[2:]]);after=float(np.linalg.norm(p1-q1));maximum=float(np.linalg.norm(v-original,axis=-1).max())
    if after<.0001-1e-10 or maximum>.001 or np.linalg.norm(v-base,axis=-1).max()>.02:raise ValueError('Clearance or unchanged displacement bounds failed')
    a.destination.mkdir(parents=True,exist_ok=False);d['offset']=v-base;np.savez(a.destination/'surface_corrective.npz',**d)
    report=dict(candidate_only=True,source=str(a.source.resolve()),source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),frame=int(d['source_frame']),edges=ids.tolist(),before_gap_m=before,after_gap_m=after,maximum_change_m=maximum,pose_unchanged=True,independent_collision_audits_required=True)
    (a.destination/'edge_clearance_receipt.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main()
