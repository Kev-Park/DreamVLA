"""Find a coherent XY stance proposal after attributed arm/body obstruction.

Keep world object/scene/grasp targets fixed. Feet translate together with the
proposed initial stance, then remain planted. Sampled whole-body IK and exact
geometry guide the proposal only; full trajectory and native pickup checks are
mandatory. No motion references or qualification are exported here.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .reference_diagnostics import RegisteredModel, digest
from .supported_carry_clearance import SupportedCarryProblem


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['assets','worker','checkpoint','output']:
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    receipt=json.loads(a.checkpoint.with_suffix('.json').read_text())
    c=copy.deepcopy(receipt['reference_metadata'])
    refs=Path(json.loads(a.assets.read_text())['reference_dir'])
    model=RegisteredModel(refs,c);clock,_,objects,names=model.load()
    with np.load(a.worker/'states'/(c['clip']+'_candidate.npz')) as z:parent=z['qpos'].copy()
    with np.load(c['grasp_motion_targets']['path']) as z:parent[:,36:]=z['finger_physical_target']
    with np.load(a.checkpoint) as z:state=z['qpos'].copy();np.testing.assert_array_equal(clock,z['time'])
    checksum=digest(a.checkpoint);assert checksum==receipt['state_sha256']
    P=SupportedCarryProblem(model,parent,objects,names,1,None,a.output.parent,parent.copy())
    P.add_collisions(state);P.bad_intervals(state)
    severe=sorted(P.actionable_bad,key=P.actionable_bad.get,reverse=True)
    selected=[]
    for i in severe:
        if all(abs(i-j)>12 for j in selected):selected.append(i)
        if len(selected)>=5:break
    arrival=c['grasp_motion_targets'];metadata=json.loads(Path(arrival['metadata']).read_text())
    selected=sorted(set(selected+[metadata['wrist_arrival_frame'], metadata['grasp_frame']]))
    selected=[i for i in selected if 0<i<len(state)-1]
    n=len(selected);k=P.k;assert n and P.actionable_depth>.001
    # Use all discovered collision pairs at all sampled poses. New contacts
    # remain discoverable by the subsequent independent full-scene audit.
    pairs=sorted(P.pairs)
    targets=[]
    for i in selected:targets.append({**P.anchor,**P.source_wrists(i,0.)})
    seed=np.r_[0.,0.,state[np.ix_(selected,P.indices)].ravel()]
    lower=np.r_[-.12,-.12,P.low[selected].ravel()]
    upper=np.r_[.12,.12,P.high[selected].ravel()]
    root_basis=model.R.T[:,:2]

    def residual(v,jac=False):
        rows=[];offset=np.r_[v[:2],0.];total=len(v)
        for slot,i in enumerate(selected):
            q=state[i].copy();q[P.indices]=v[2+slot*k:2+(slot+1)*k];q[:3]+=offset
            model.pose(q,objects[i],names,collisions=False)
            def block(J,global_J):
                out=np.zeros((len(J),total));out[:,:2]=global_J
                out[:,2+slot*k:2+(slot+1)*k]=J;return out
            for body,(position,basis) in targets[slot].items():
                planted=body in P.anchor
                target=position+(root_basis@v[:2] if planted else 0.)
                if jac:
                    A,B=P.spatial(body)
                    rows.extend([block(1000*A,np.zeros((3,2)) if planted else 1000*root_basis),
                                 block(-100*B,np.zeros((3,2)))])
                else:
                    rows.extend([1000*(model.d.xpos[body]-target),
                                 100*Rotation.from_matrix(basis@model.d.xmat[body].reshape(3,3).T).as_rotvec()])
            for ga,gb in pairs:
                if not P.pair_controllable(ga,gb,i):continue
                gap,gradient=P.gap_gradient(ga,gb)
                if jac:
                    rows.append(block((3000*gradient if gap<.0005 else np.zeros(k))[None,:],
                                      (3000*gradient[:2] if gap<.0005 else np.zeros(2))[None,:]))
                else:rows.append(np.array([3000*min(0.,gap-.0005)]))
            weight=np.r_[np.full(3,1.),np.full(29,.03)]
            if jac:rows.append(block(np.diag(weight),np.zeros((k,2))))
            else:rows.append(weight*(v[2+slot*k:2+(slot+1)*k]-seed[2+slot*k:2+(slot+1)*k]))
        if jac:
            row=np.zeros((2,total));row[:,:2]=np.eye(2)*.1;rows.append(row)
            return np.vstack(rows)
        rows.append(.1*v[:2]);return np.concatenate(rows)

    fit=least_squares(residual,np.clip(seed,lower,upper),jac=lambda v:residual(v,True),
                      bounds=(lower,upper),max_nfev=200,ftol=1e-9,xtol=1e-9,gtol=1e-9)
    evidence=dict(complete=True,method=__doc__,source_checkpoint_sha256=checksum,
                  source_worker_report_sha256=digest(a.worker/'report.json'),
                  clip=c['clip'],sample_frames=selected,initial_root_translation_world_m=[*fit.x[:2],0.],
                  bound_per_axis_m=.12,optimizer_status=int(fit.status),evaluations=fit.nfev,
                  before_residual_norm=float(np.linalg.norm(residual(seed))),
                  after_residual_norm=float(np.linalg.norm(residual(fit.x))),
                  sample_residual_maximum=float(abs(residual(fit.x)).max()),
                  references_exported=False,accepted=False,training_gate_passed=False)
    a.output.write_text(json.dumps(evidence,indent=2));print('STANCE_PROPOSAL',evidence,flush=True)


if __name__=='__main__':main()
