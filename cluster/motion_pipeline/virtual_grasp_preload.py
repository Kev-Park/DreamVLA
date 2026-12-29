"""Fit virtual PD setpoints while preserving the nonpenetrating physical reference.

These joint targets intentionally request compression into the object. They are
control proposals, never kinematic motion references, and require native tests.
No policy interface or production action law is modified by this generator.
"""
import argparse,json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from .reference_diagnostics import RegisteredModel,digest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--references',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    manifest=json.loads((a.references/'manifest.json').read_text());rows=[]
    for clip in manifest['clips']:
        model=RegisteredModel(a.references,clip);_,Q,obj,names=model.load();frame=sum(clip['contact_interval'])//2;q=Q[frame].copy();o=obj[frame];model.pose(q,o,names)
        selected=[j for j,n in enumerate(names[29:]) if any(n.startswith(s+'_') for s in clip['active_hands'])];columns=36+np.array(selected);joints=np.array([model.m.joint(names[29+j]).id for j in selected]);dofs=model.m.jnt_dofadr[joints]
        pairs=[]
        for side in clip['active_hands']:
            for digit in ['thumb','index','middle']:
                gap=model.gaps(model.hands[side][digit]);assert gap['pair'] is not None;pairs.append(tuple(model.m.geom(n).id for n in gap['pair']))
        low=np.maximum(model.m.jnt_range[joints,0],q[columns]-.20);high=np.minimum(model.m.jnt_range[joints,1],q[columns]+.20)
        cases=[]
        for depth in [0.,.0005,.001,.002,.004,.008,.012,.016]:
            def residual(v,jacobian=False):
                probe=q.copy();probe[columns]=v;model.pose(probe,o,names,collisions=False);values=[];jac=[]
                for ga,gb in pairs:
                    points=np.zeros(6);gap=mj.mj_geomDistance(model.m,model.d,ga,gb,.05,points);values.append(400*(gap+depth));gradient=np.zeros(len(columns))
                    if abs(gap)>1e-9:
                        normal=(points[3:]-points[:3])/gap
                        if normal@(model.d.geom_xpos[gb]-model.d.geom_xpos[ga])<0:normal=-normal
                        P,A=np.zeros((2,3,model.m.nv));mj.mj_jac(model.m,model.d,P,A,points[:3],int(model.m.geom_bodyid[ga]));gradient=-400*normal@P[:,dofs]
                    jac.append(gradient)
                return np.r_[values,.05*(v-q[columns])] if not jacobian else np.vstack([jac,np.eye(len(columns))*.05])
            fit=least_squares(residual,np.clip(q[columns],low+1e-9,high-1e-9),jac=lambda v:residual(v,True),bounds=(low,high),max_nfev=60,ftol=1e-10,xtol=1e-10,gtol=1e-10)
            target=q[36:].copy();target[selected]=fit.x
            cases.append(dict(parameter=depth,parameter_name='virtual_compression_m',command_targets=target.tolist(),virtual_contact_residual=float(np.linalg.norm(residual(fit.x)[:len(pairs)])),maximum_joint_offset_rad=float(abs(fit.x-q[columns]).max()),physical_reference_unchanged=True))
        rows.append(dict(clip=clip['clip'],source_reference_sha256=clip['reference_sha256'],frame=frame,cases=cases));print('VIRTUAL_PRELOADS',clip['clip'],flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(dict(complete=True,accepted=False,method=__doc__,reference_manifest_sha256=digest(a.references/'manifest.json'),validation_cases=rows),indent=2))


if __name__=='__main__':main()
