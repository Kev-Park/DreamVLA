"""Calibrated arm proposal test on the actual seven-axis G1 chains.

Run with ssik 9.4.1. Only scalar diagnostics are persisted. This experiment
does not write reference poses. Compare proposals at common scene snapshots
and use independently computed FK to reject spurious IK solutions.
"""
import argparse
from pathlib import Path
import json
from time import perf_counter
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
import mujoco as mj
import ssik
from .reference_diagnostics import RegisteredModel, digest

PARTS=("shoulder_pitch","shoulder_roll","shoulder_yaw","elbow","wrist_roll","wrist_pitch","wrist_yaw")


def local_pose(model, side):
    T=np.eye(4)
    wrist=model.m.body(side+"_wrist_yaw_link").id
    parent=model.m.body("torso_link").id
    inv=model.d.xmat[parent].reshape(3,3).T
    T[:3,:3]=inv@model.d.xmat[wrist].reshape(3,3)
    T[:3,3]=inv@(model.d.xpos[wrist]-model.d.xpos[parent])
    return T


def chain(model, side, names):
    frames=np.tile(np.eye(4),(8,1,1))
    axes,cols,limits=[],[],[]
    prev=model.m.body("torso_link").id
    for i,part in enumerate(PARTS):
        name=f"{side}_{part}_joint"
        cols.append(names.index(name)+7)
        joint=model.m.joint(name)
        body=int(joint.bodyid[0])
        assert model.m.body_parentid[body]==prev and np.linalg.norm(joint.pos)<1.e-8
        prev=body
        frames[i,:3,:3]=Rotation.from_quat(model.m.body_quat[body,[1,2,3,0]]).as_matrix()
        frames[i,:3,3]=model.m.body_pos[body]
        axes.append(joint.axis.copy())
        limits.append(joint.range.copy())
    return ssik.Manipulator.from_transforms(frames,axes,limits=limits),np.array(cols),np.array(limits)


def numerical(arm, limits, target, seed):
    # Generate a bounded numerical IK proposal from a given seed.
    def residual(x):
        T=arm.fk(x)
        e=Rotation.from_matrix(T[:3,:3]@target[:3,:3].T).as_rotvec()
        return np.r_[T[:3,3]-target[:3,3],.2*e]
    fit=least_squares(residual,np.clip(seed,*limits.T),bounds=tuple(limits.T),max_nfev=45,
                      method="dogbox",gtol=1e-10,ftol=1e-10,xtol=1e-10)
    return fit.x


def bench(refs,c,side):
    m=RegisteredModel(refs,c)
    t,q,obj,names=m.load()
    arm,cols,limits=chain(m,side,names)
    print(c["clip"],side,arm.solver_name,flush=True)
    rng=np.random.default_rng(1207)
    start=c["contact_interval"][0]
    indices=sorted(set([max(1,start-48),start-15,start,min(len(t)-1,start+22)]))
    results=[]
    for idx in indices:
        m.pose(q[idx],obj[idx],names)
        parent=local_pose(m,side)
        x=q[idx,cols]
        delta=float(np.abs(arm.fk(x)-parent).max())
        assert delta<1e-6,delta
        for move in (0.,.025):
            goal=parent.copy()
            torso=m.m.body("torso_link").id
            axes=m.R@m.d.xmat[torso].reshape(3,3)
            goal[:3,3]+=axes.T@np.array([0.,0.,move])
            seed=q[max(0,idx-3),cols]
            for method in ["ssik","numerical"]:
                then=perf_counter()
                if method=="ssik":
                    proposals=[s.q for s in arm.solve(goal,q_seed=seed,respect_limits=True)]
                else:
                    seeds=[seed,seed+rng.normal(0,.18,7),seed+rng.normal(0,.35,7)]
                    proposals=[numerical(arm,limits,goal,v) for v in seeds]
                cost=perf_counter()-then
                valid=[]
                distinct=[]
                for candidate in proposals:
                    if (not np.isfinite(candidate).all() or (candidate<limits[:,0]-1e-6).any()
                            or (candidate>limits[:,1]+1e-6).any()):continue
                    z=q[idx].copy()
                    z[cols]=candidate
                    m.pose(z,obj[idx],names)
                    check=local_pose(m,side)
                    residual=np.linalg.norm(check[:3,3]-goal[:3,3])
                    angle=Rotation.from_matrix(check[:3,:3]@goal[:3,:3].T).magnitude()
                    if residual>1e-4 or angle>1e-3:continue
                    if any(np.max(np.abs(candidate-y))<.025 for y in distinct):continue
                    distinct.append(candidate)
                    hits=[a for a in m.collisions() if any(b.startswith(side+"_") and
                          any(k in b for k in ["finger","shoulder","wrist","elbow","hand"]) for b in a["bodies"])]
                    bad=[a for a in hits if a["depth_m"]>(.003 if a["category"]=="object_robot" and
                         any("_hand_" in b or b.endswith("wrist_yaw_link") for b in a["bodies"]) else .001)]
                    valid.append(dict(clear=not bad,max_delta_rad=float(abs(candidate-x).max()),
                                      fk_position_m=float(residual),fk_angle_rad=float(angle)))
                results.append(dict(frame=idx,time_s=t[idx],wrist_raise_m=move,method=method,
                   raw=len(proposals),distinct=len(valid),clear=sum(r["clear"] for r in valid),
                   local_clear=sum(r["clear"] and r["max_delta_rad"]<=.4 for r in valid),
                   best_clear_delta_rad=min((v["max_delta_rad"] for v in valid if v["clear"]),default=None),
                   query_s=cost,with_verification_s=perf_counter()-then,fk_model_error=delta))
                m.pose(q[idx],obj[idx],names)
    return dict(clip=c["clip"],side=side,reference_sha256=c["reference_sha256"],solver=arm.solver_name,rows=results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("references",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    manifest=a.references/"manifest.json"
    out=dict(ssik=ssik.__version__,sha256=digest(manifest),complete=False,arms=[],
             scope="Static proposals only, no path or hardware performance claim. FK tolerance 0.1 mm / 1 mrad. Distinct at 0.025 rad.")
    for c in json.loads(manifest.read_text())["clips"]:
        for side in c["active_hands"]:
            out["arms"].append(bench(a.references,c,side))
            (a.output/"progress.json").write_text(json.dumps(out,indent=2))
    out["summary"]=[]
    for method in ["ssik","numerical"]:
        for height in [0.,.025]:
            r=[e for arm in out["arms"] for e in arm["rows"] if e["method"]==method and e["wrist_raise_m"]==height]
            row=dict(method=method,raise_m=height,n=len(r),solved=sum(v["distinct"]>0 for v in r),
                     clear=sum(v["clear"]>0 for v in r),distinct_clear=sum(v["clear"] for v in r),
                     locally_clear=sum(v["local_clear"]>0 for v in r),
                     median_ms=1000*float(np.median([v["query_s"] for v in r])),
                     median_verified_ms=1000*float(np.median([v["with_verification_s"] for v in r])))
            out["summary"].append(row)
            print(row,flush=True)
    out["complete"]=True
    (a.output/"report.json").write_text(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
