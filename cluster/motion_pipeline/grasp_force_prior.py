"""Static force/actuator consistency for native grasp hypotheses.

Small positive gaps are projected to candidate contacts for this necessary
screen only. Native acquisition/retention must validate every proposed target.
"""
import argparse,json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.optimize import linprog
from .reference_diagnostics import RegisteredModel,digest


def solve(model,q,obj,names,coupled=False,required_digits=None):
    model.m.opt.gravity[:]=model.R.T@np.array([0.,0.,-9.81]);model.pose(q,obj,names);mj.mj_forward(model.m,model.d)
    active=[j for j,n in enumerate(names[29:]) if any(n.startswith(s+'_') for s in model.clip['active_hands'])]
    joints=np.array([model.m.joint(names[29+j]).id for j in active]);dofs=model.m.jnt_dofadr[joints];mass=model.clip['mass_kg'];W=[];T=[];contacts=[]
    center=model.d.xipos[model.obj]
    for side in model.clip['active_hands']:
        for digit in (required_digits[side] if required_digits is not None else ['thumb','index','middle']):
            gap=model.gaps(model.hands[side][digit])
            if gap['pair'] is None or gap['gap_m']>.003:return dict(feasible=False,reason='Required digit lacks close geometric evidence',gap=gap)
            ga,gb=[model.m.geom(n).id for n in gap['pair']];points=np.zeros(6);distance=mj.mj_geomDistance(model.m,model.d,ga,gb,.03,points)
            if abs(distance)<1e-9:return dict(feasible=False,reason='Degenerate contact normal')
            normal=(points[3:]-points[:3])/distance
            if normal@(model.d.geom_xpos[gb]-model.d.geom_xpos[ga])<0:normal=-normal
            axis=np.array([0.,0.,1.]) if abs(normal[2])<.9 else np.array([1.,0.,0.]);t=np.cross(normal,axis);t/=np.linalg.norm(t);u=np.cross(normal,t)
            mu=min(.5,float(model.m.geom_friction[ga,0]),float(model.m.geom_friction[gb,0]));forces=normal[:,None]+mu*np.stack([t,-t,u,-u],axis=1)
            W.append(np.r_[forces,np.cross((points[3:]-center)[None,:],forces.T).T])
            P,A=np.zeros((2,3,model.m.nv));mj.mj_jac(model.m,model.d,P,A,points[:3],int(model.m.geom_bodyid[ga]));T.append(P[:,dofs].T@forces)
            contacts.append(dict(side=side,digit=digit,gap_m=float(distance),geoms=gap['pair'],normal=(model.R@normal).tolist()))
    W=np.concatenate(W,axis=1);T=np.concatenate(T,axis=1);bias=model.d.qfrc_bias[dofs]
    positions=q[36+np.array(active)];ranges=model.m.jnt_range[joints]
    lower=np.maximum(-3.,15*(ranges[:,0]-positions));upper=np.minimum(3.,15*(ranges[:,1]-positions))
    force_target=np.r_[model.R.T@np.array([0.,0.,mass*9.81]),np.zeros(3)]
    if not coupled:
        fit=linprog(np.ones(W.shape[1]),A_ub=np.r_[T,-T],b_ub=np.r_[upper-bias,-lower+bias],A_eq=W,b_eq=force_target,bounds=(0,None),method='highs')
        weights=fit.x if fit.success else None
    else:
        B=np.zeros((len(active),len(model.clip['active_hands'])*4));cols=0
        for side in model.clip['active_hands']:
            for digit in ['thumb','index','middle']:
                for k,j in enumerate(active):
                    n=names[29+j]
                    if n.startswith(side+'_hand_'+digit+'_') and not n.endswith('thumb_0_joint'):B[k,cols]=(1 if digit=='thumb' else -1)*(1 if side=='left' else -1)
                cols+=1
            for k,j in enumerate(active):
                if names[29+j]==side+'_hand_thumb_0_joint':B[k,cols]=1
            cols+=1
        Aeq=np.block([[W,np.zeros((6,cols))],[T,-15*B]])
        fit=linprog(np.r_[np.ones(W.shape[1]),np.zeros(cols)],A_ub=np.block([[np.zeros((len(active),W.shape[1])),15*B],[np.zeros((len(active),W.shape[1])),-15*B]]),b_ub=np.r_[upper,-lower],A_eq=Aeq,b_eq=np.r_[force_target,-bias],bounds=[(0,None)]*W.shape[1]+[(-.24,.24)]*cols,method='highs')
        weights=fit.x[:W.shape[1]] if fit.success else None
    result=dict(feasible=bool(fit.success),status=str(fit.message),coupled=bool(coupled),contacts=contacts,mass_kg=mass,torque_limit_Nm=3.,stiffness_Nm_rad=15.,friction_coefficient_upper_bound=.5)
    if weights is not None:
        torque=T@weights+bias;target=q[36:].copy();target[active]=positions+torque/15
        result.update(contact_force_weights_N=weights.tolist(),finger_torque_Nm=torque.tolist(),command_targets=target.tolist(),force_balance_residual=float(np.linalg.norm(W@weights-force_target)))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--references',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();manifest=json.loads((a.references/'manifest.json').read_text());rows=[]
    for c in manifest['clips']:
        model=RegisteredModel(a.references,c);_,q,obj,names=model.load();i=sum(c['contact_interval'])//2
        rows.append(dict(clip=c['clip'],independent=solve(model,q[i],obj[i],names),coupled=solve(model,q[i],obj[i],names,True)))
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(dict(complete=True,accepted=False,reference_manifest_sha256=digest(a.references/'manifest.json'),method=__doc__,clips=rows),indent=2));print([(r['clip'],r['independent']['feasible'],r['coupled']['feasible']) for r in rows])
