"""Compare contact-distance Jacobians to finite differences on native states."""
import argparse,json
from pathlib import Path
import numpy as np
import mujoco as mj
from .reference_diagnostics import RegisteredModel,digest

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--references',type=Path,required=True);p.add_argument('--trace',type=Path,required=True)
p.add_argument('--clip',required=True);p.add_argument('--times',type=float,nargs='+',required=True)
p.add_argument('--output',type=Path,required=True);a=p.parse_args()
c=next(v for v in json.loads((a.references/'manifest.json').read_text())['clips'] if v['clip']==a.clip)
model=RegisteredModel(a.references,c);m,d=model.m,model.d
with np.load(a.trace) as z:t=z['time'];Q=z['qpos'];O=z['object_pose_wxyz'];names=z['joint_names'].tolist()
selected=[j for j,n in enumerate(names) if any(k in n for k in ['shoulder','elbow','wrist'])]
dofs=np.array([m.jnt_dofadr[m.joint(names[j]).id] for j in selected]);rows=[]
for stamp in a.times:
    i=int(np.argmin(abs(t-stamp)));model.pose(Q[i],O[i],names);contacts=[(int(c.geom1),int(c.geom2),float(c.dist)) for c in d.contact if c.dist<-.001 and 'robot' in [model.kinds[int(c.geom1)],model.kinds[int(c.geom2)]]]
    for ga,gb,depth in sorted(contacts,key=lambda v:v[2])[:4]:
        points=np.zeros(6);gap=mj.mj_geomDistance(m,d,ga,gb,10.,points);normal=(points[3:]-points[:3])/gap
        flipped=normal@(d.geom_xpos[gb]-d.geom_xpos[ga])<0
        if flipped:normal=-normal
        A,B=np.zeros((2,3,m.nv));mj.mj_jac(m,d,A,None,points[:3],int(m.geom_bodyid[ga]));mj.mj_jac(m,d,B,None,points[3:],int(m.geom_bodyid[gb]));analytic=normal@(B[:,dofs]-A[:,dofs]);finite=[]
        for j in selected:
            values=[]
            for sign in [1.,-1.]:
                q=Q[i].astype(np.float64);q[7+j]+=sign*1e-5;model.pose(q,O[i],names,collisions=False);values.append(mj.mj_geomDistance(m,d,ga,gb,10.,None))
            finite.append((values[0]-values[1])/2e-5)
        model.pose(Q[i],O[i],names,collisions=False);finite=np.array(finite)
        rows.append(dict(time_s=float(t[i]),geoms=[m.geom(g).name for g in [ga,gb]],bodies=[m.body(m.geom_bodyid[g]).name for g in [ga,gb]],gap_m=gap,normal_flipped=bool(flipped),maximum_gradient_error_m_per_rad=float(abs(analytic-finite).max()),analytic=analytic.tolist(),finite=finite.tolist()))
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(dict(complete=True,trace_sha256=digest(a.trace),joint_names=[names[j] for j in selected],rows=rows),indent=2))
print(json.dumps([dict(time_s=v['time_s'],bodies=v['bodies'],error=v['maximum_gradient_error_m_per_rad'],flipped=v['normal_flipped']) for v in rows]),flush=True)
