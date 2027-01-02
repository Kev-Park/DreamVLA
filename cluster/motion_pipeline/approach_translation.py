"""Test a rigid initial translation across the approach, then refit the arms.

Only for approved embodiment adaptation after documented arm-only failures.
The simulator starts the body once at a new position. All the cameras, room
and object samples stay in their original frames. A measured acquisition
supplies a target for preserving the palm position from the new stance.
A shifted result cannot pass through the command-only exporter.
"""
import argparse
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation

from .carry_refinement import fade
from .coupled_patch import box_step, features, fit_cubic, run_proposals
from .grip_clock import measured_grip
from .reach_placement import arm_evidence
from .reference_diagnostics import RegisteredModel, digest
from .response_basis import source, observe
from .support_ik import leg_hash


def directions(c, q, obj, close, drift, tabletop):
    """Choose the directions in scene coordinates from the reach and grip."""
    sides = c["active_hands"]
    front = Rotation.from_quat(q[close,[4,5,6,3]]).as_matrix()[:2,0]
    front /= max(1.e-8, np.linalg.norm(front))
    unit = obj[0,:2] - q[close,:2]
    if unit@front < .06:
        unit = front
    forward = unit/np.linalg.norm(unit)
    if tabletop:
        # Check the boundary at which a free arm no longer skims the rim.
        # Do not require the grasping arm to follow a large displacement.
        for mm in (2.,5.,9.,15.,24.):
            for gain in (0.,1.):
                yield -mm*forward, gain, 0.
        for mm in (17.,30.):
            for angle in (-.38,.38):
                R = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
                yield -mm*(R@forward),.81,0.
        return
    side = np.array([-front[1],front[0]])
    if len(sides)==1:
        # Place the hip on the far side of the active wrist, with a
        # reverse-direction control. No rotation of the body is imposed.
        side *= 1 if "right" in sides else -1
        for mm in (20.,47.,79.):
            for gain in (0.,.80,1.28):
                yield side*mm, gain,0.
        for mm in (44.,76.):
            for gain in (.68,1.18):
                yield (.77*side-.62*front)*mm, gain, .12
        yield -19.*side,.83,0.
    else:
        # A bilateral grip needs space for *both* knees. Use measured
        # common motion of the pelvis plus a small sideways alternative.
        rear = -(drift[:2]+.07*front)
        rear /= max(.01,np.linalg.norm(rear))
        for mm in (15.,33.,55.,86.):
            for gain in (.6,1.16):
                yield mm*rear,gain,.09
        for mm in (41.,69.,89.):
            for sign in (-1.,1.):
                yield mm*(.69*rear+.31*sign*side),1.,.04


def propose(picks, failures, refs,c,records,manifest,blocks,limits):
    clip=c["clip"]
    prior_job, tag=picks[clip]
    options={x["variant"]:x for x in blocks if x["root"]==prior_job}
    b=options[tag]
    doc,src=source(b)
    assert not doc.get("initial_stance") and not doc.get("initial_placement")
    attempts=failures[clip]
    assert len({r["job"] for r in attempts})>=2 and not any(r["passed"] for r in attempts)
    m=RegisteredModel(refs,c)
    t,q,obj,names=m.load()
    assert names==b["names"]
    timing=measured_grip(records,manifest,c,t,obj)
    assert src["timing"]==timing
    close=timing["closure_frame"]
    lift=timing["first_lift_frame"]
    with np.load(records/(clip+".npz"),allow_pickle=False) as f:
        record=dict(f)
    end=t[np.flatnonzero(record["carry"])[-1]]
    # Use measured positions through lift, including the misses. Require
    # a common reference, fixed lower-body command and timing provenance.
    samples=observe(b,doc,["pelvis"],t[close:lift+1])
    assert samples is not None
    drift=np.median(samples[:,:,0]-q[None,close:lift+1,:3],axis=(0,1))
    sides=c["active_hands"]
    cols=np.array([i for i,n in enumerate(names[:29]) if
                   any(n.startswith(s+"_") for s in sides)
                   and any(k in n for k in ("shoulder","wrist","elbow"))])
    dofs=m.m.jnt_dofadr[[m.m.joint(names[i]).id for i in cols]]
    legs=[i for i,n in enumerate(names[:29]) if any(k in n for k in ("ankle_","knee_","hip_"))]
    hard=m.m.jnt_range[[m.m.joint(names[k]).id for k in cols]]
    a=b["arms"].astype(float)
    lo=np.minimum(0.,np.maximum(-.399,hard[:,0]-q[:,7+cols])-a[:,cols])
    hi=np.maximum(0.,np.minimum(.399,hard[:,1]-q[:,7+cols])-a[:,cols])
    # The previous fit may already have used the wrist limit. Respect it
    # while giving a displaced object-facing finger pad a full constraint.
    _,J,_,ok=features(m,c,t,names,q,obj,record,b,cols,dofs)
    assert min(ok[close:lift+1])>.94
    J=J[:,:,:7]
    M=J.reshape(len(t),-1,len(cols))
    if len(sides)==2:
        M=np.concatenate((M,(J[:,0]-J[:,1]).reshape(len(t),-1,len(cols))),axis=1)
    gate=fade((t-t[close]+1.51)/1.04)*fade((t-t[4])/.60)
    if end<t[-1]-.55:
        gate*=fade((end+.88-t)/.70)
    meta=dict(clip=clip,timing=timing,source=b["root"],source_variant=tag,active_hands=sides,
              stage=src.get("stage","placement"),parameters={},initial_xy_m={},
              support_ik={},settle_time_s={},placement_evidence=dict(
              arm_only=attempts,drift_m=drift.tolist(),source_report=digest(b["path"]/"report.json"),
              source_cases=[r["data_sha256"] for r,_ in b["cases"]],
              fixed_world_target=True,origin_height_unchanged=True,
              offset_applied="once at initialization"))
    out={}
    def save(label,origin,arm,shift,params):
        assert not arm[:4].any() and np.isfinite(arm).all() and abs(arm).max()<.40001
        proof=src["support_ik"][origin]
        assert leg_hash(arm[:,legs])==proof["leg_sha256"]
        assert np.array_equal(arm[:,legs],options[origin]["arms"][:,legs])
        assert np.linalg.norm(shift)<=.1
        meta["support_ik"][label]=proof
        meta["parameters"][label]=params
        meta["initial_xy_m"][label]=shift.tolist()
        if origin in src.get("settle_time_s",{}):
            meta["settle_time_s"][label]=src["settle_time_s"][origin]
        out[label]=arm,options[origin]["hands"]
    save("control","control",options["control"]["arms"],np.zeros(2),None)
    save("parent",tag,a,np.zeros(2),None)
    tabletop=tag in src.get("settle_time_s",{}) and obj[0,2]>.45
    for i,(mm,gain,lead) in enumerate(directions(c,q,obj,close,drift,tabletop)):
        shift=mm*.001
        rhs=np.zeros(M.shape[:2])
        rhs[:,:21*len(sides)]=np.tile(-np.r_[shift,0.]*gain,len(sides)*7)
        step=box_step(M,rhs,lo,hi,.065)
        d=fit_cubic(t,step*ok[:,None])
        if lead:
            d=np.column_stack([np.interp(t+lead,t,z) for z in d.T])
        arm=a.copy()
        arm[:,cols]+=gate[:,None]*np.clip(d,lo,hi)
        info=dict(mm=mm.tolist(),grasp_fraction=gain,lead_s=lead,
                  max_correction_rad=float(abs(arm-a).max()))
        save("move%02d"%i,tag,arm,shift,info)
    assert len(out)==16
    return out,names,meta


def main(assets,records,output,history,pick,seed,archive,arms):
    choices={c:(j,v) for c,j,v in pick}
    assert len(choices)==len(pick)==6
    bundle=json.loads(assets.read_text())
    failures=arm_evidence(archive,arms,digest(Path(bundle["reference_dir"])/"manifest.json"))
    def recipe(*args):
        return propose(choices,failures,*args)
    run_proposals(assets,records,history,output,seed,recipe,__doc__,early_ramp=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","records","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--history",nargs=2,type=Path,action="append",required=True)
    p.add_argument("--pick",nargs=3,action="append",required=True,metavar=("CLIP","JOB","VARIANT"))
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--arms",type=Path,nargs="+",required=True)
    p.add_argument("--seed",type=int,required=True)
    main(**vars(p.parse_args()))
