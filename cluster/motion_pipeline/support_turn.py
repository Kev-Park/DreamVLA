"""Test a body turn when the wrist runs into a knee or hip.

Perturb the pelvis of a *command* skeleton. Re-solve both six-axis legs
against the original ankle frames. Check the actual command by independent
FK. The real simulated body remains dynamic and starts in the same pose.
A clear route in this calculation does not certify clearance in execution.
"""
from pathlib import Path
import argparse

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .carry_refinement import fade
from .coupled_patch import run_proposals
from .grip_clock import measured_grip
from .loaded_support import preshift
from .reference_diagnostics import RegisteredModel
from .response_basis import source
from .support_ik import SupportIK, leg_hash, mv, norm


def verify(ik, angles, shift, yaw):
    """Native FK of the full turned posture at every sample, both feet."""
    raw, state = ik.model.m, ik.model.d
    root = ik.root.copy()
    turns = yaw[:,None]*ik.model.R[2]
    root[:,:3] += shift@ik.model.R
    start = Rotation.from_quat(root[:,[4,5,6,3]])
    rot = Rotation.from_rotvec(turns)*start
    root[:,3:] = rot.as_quat()[:,[3,0,1,2]]
    p, R = [], []
    for i,q in enumerate(root):
        state.qpos[:7] = q
        state.qpos[ik.jcols] = ik.ang[i]+angles[i]
        mj.mj_kinematics(raw,state)
        p.append(state.xpos[ik.ankles])
        R.append(state.xmat[ik.ankles])
    dp = norm(np.stack(p)-ik.feet)
    relative = np.stack(R).reshape(-1,3,3)@ik.matrix.reshape(-1,3,3).transpose(0,2,1)
    dr = Rotation.from_matrix(relative).magnitude()
    assert dp.max()<.001 and dr.max()<.004
    assert np.isfinite(angles).all() and abs(angles).max()<=.395
    assert (angles>=ik.low-1.e-5).all() and (angles<=ik.high+1.e-5).all()
    return dict(max_position_mm=float(dp.max()*1000),max_rotation_rad=float(dr.max()),
                max_leg_change_rad=float(abs(angles).max()),leg_sha256=leg_hash(angles),
                peak_virtual_translation_mm=float(1000*norm(shift).max()),
                displacement_sha256=leg_hash(shift),displacement_m=shift.tolist(),
                reset_frames=4,virtual_turn_sha256=leg_hash(yaw),virtual_turn_rad=yaw.tolist(),
                max_yaw_rad=float(abs(yaw).max()))


def turn(ik, legs, origin, shift, yaw):
    """Rotate about the world vertical through the commanded pelvis."""
    assert not yaw[:4].any() and not shift[:4].any() and not legs[:4].any()
    pivot = np.repeat(ik.root[:,:3],2,axis=0)
    base = legs[:,ik.order].reshape(-1,6)
    # A loaded crouch may already sit on one joint limit. Back off the
    # increment smoothly near those frames only. Do not clip individual
    # joint angles or relax either of the independent ankle tests.
    scale = np.ones(len(yaw))
    for attempt in range(16):
        tr = origin+scale[:,None]*shift
        fixed = (scale==0.) | ((yaw==0.) & ~shift.any(1))
        rr = -(scale*yaw)[:,None]*ik.model.R[2]
        rv = np.repeat(rr,2,axis=0)
        Q = Rotation.from_rotvec(rv).as_matrix()
        target = pivot+mv(Q,ik.P-pivot-np.repeat(tr@ik.model.R,2,axis=0))
        x = base.copy()
        for _ in range(15):
            pos,delta,J = ik.fk(x)
            # Spatial orientation error, in the original leg frame.
            rot = Rotation.from_rotvec(delta)
            er = (rot*Rotation.from_rotvec(-rv)).as_rotvec()
            residual = np.c_[pos-target,.17*er]
            if np.max(abs(residual))<.000002:
                break
            T = J.transpose(0,2,1)
            adj = np.linalg.solve(T@J+np.eye(6)*.00004,T@residual[...,None])[...,0]
            x -= adj/np.maximum(1.,np.max(abs(adj),axis=1,keepdims=True)/.24)
        angles = x.reshape(-1,12)[:,np.argsort(ik.order)]
        angles[fixed] = legs[fixed]
        pos, delta, _ = ik.fk(angles[:,ik.order].reshape(-1,6))
        fail = (np.any((angles<ik.low-.00001)|(angles>ik.high+.00001),axis=1)
                |(norm(tr)>.16) | (norm(pos-target).reshape(-1,2).max(1)>.00095)
                |(norm(delta-rv).reshape(-1,2).max(1)>.0039))
        if fail.any():
            if (fail&fixed).any():
                raise ValueError(("Incoming posture failed verification",np.flatnonzero(fail&fixed)))
            dist = abs(np.arange(len(yaw))[:,None]-np.flatnonzero(fail)).min(axis=1)
            drop = .6 if attempt<6 else 0.
            scale *= drop+(1.-drop)*fade((dist-3)/17.)
            continue
        if np.max(abs(scale*yaw))<.001:
            raise ValueError("No measurable turn survived the joint and ankle checks")
        audit = verify(ik,angles,tr,yaw*scale)
        audit.update(scale=scale.tolist(),predecessor_leg_sha256=leg_hash(legs))
        return angles,audit
    raise ValueError("No turned posture met the original ankle and leg constraints")

def propose(picks,refs,c,records,manifest,blocks,limits):
    clip = c["clip"]
    job, key, side = picks[clip]
    assert side in ("left","right")
    b, = [v for v in blocks if v["root"]==job and v["variant"]==key]
    ctrl, = [v for v in blocks if v["root"]==job and v["variant"]=="control"]
    doc, spec = source(b)
    assert not any(spec.get("initial_xy_m",{}).get(key,[]))
    assert spec["support_ik"][key].get("virtual_turn_rad") is None
    m = RegisteredModel(refs,c)
    t,q,obj,names = m.load()
    assert names==b["names"]==ctrl["names"]
    ik = SupportIK(m,q,obj,names)
    legs = b["arms"][:,ik.cols].astype(float)
    assert leg_hash(legs)==spec["support_ik"][key]["leg_sha256"]
    origin = preshift(ik,legs)
    timing = measured_grip(records,manifest,c,t,obj)
    assert timing==spec["timing"]
    first = timing["first_lift_frame"]
    lift = t[first]
    close = t[timing["closure_frame"]]
    held = key in spec["settle_time_s"]
    if held:
        assert not legs[first-1:].any()
    with np.load(records/(clip+".npz"),allow_pickle=False) as z:
        end = t[np.flatnonzero(z["carry"])[-1]]
    # Free-body commands in the original convention. A left body turn
    # draws the left hip back. Use the opposite sign for the right side.
    sign = 1 if side=="left" else -1
    forward = Rotation.from_quat(q[:,[4,5,6,3]]).as_matrix()[:,:,0].copy()
    forward[:,2] = 0.
    forward /= np.maximum(.01,norm(forward))[:,None]
    waist = names.index("waist_yaw_joint")
    wlim = m.m.jnt_range[m.m.joint(names[waist]).id]
    low = np.maximum(-.199,wlim[0]-q[:,7+waist])
    high = np.minimum(.199,wlim[1]-q[:,7+waist])
    result = {}
    meta = dict(clip=clip,source=job,source_variant=key,stage=spec["stage"],timing=timing,
                active_hands=c["active_hands"],parameters={},support_ik={},settle_time_s={},
                source_side=side,source_case_hashes=[r["data_sha256"] for r,e in b["cases"]],
                bank_sha256=doc["command_bank_sha256"])
    def save(label,prior,body,proof,params):
        assert not body[:4].any() and abs(body).max()<=.400001
        assert (body[:,waist]>=low-.0011).all() and (body[:,waist]<=high+.0011).all()
        assert leg_hash(body[:,ik.cols])==proof["leg_sha256"]
        if prior["variant"] in spec["settle_time_s"]:
            assert not body[first-1:,ik.cols].any()
            meta["settle_time_s"][label] = spec["settle_time_s"][prior["variant"]]
        meta["support_ik"][label] = proof
        meta["parameters"][label] = params
        result[label] = (body,prior["hands"])
    for tag,v in (("control",ctrl),("parent",b)):
        save(tag,v,v["arms"],spec["support_ik"][v["variant"]],None)
    # Begin before the blocking knee arrives, or keep an already reliable
    # acquisition and turn only after loading. Include mirrored directions.
    early = max(.16,close-3.6)
    for i,(rad,retract,counter,late) in enumerate((
        (.064,.0,1.,False),(.14,.0,1.,False),(.23,.0,.76,False),
        (-.15,.0,1.,False),(-.24,.0,.68,False),(.18,.0,0.,False),
        (.08,.026,.68,False),(.20,.055,.83,False),
        (-.16,.044,.75,False),(.04,.062,0.,False),
        (.13,.0,1.,True),(.23,.038,.75,True),(-.21,.035,.75,True),
        (.05,.078,.0,True))):
        if held:
            begin = max(.15,close-2.32) if late else early
            window = fade((t-begin)/.66)*fade((close+.31-t)/.87)
            window[first-1:]=0.
        else:
            begin = lift+.12 if late else early
            window = fade((t-begin)/(.74 if late else 1.27))
            if end<t[-1]-.55:
                window *= fade((end+.70-t)/.82)
        yaw = sign*rad*window
        dz = (.038*abs(rad)+.3*retract)*window
        offset = -forward*(retract*window)[:,None]
        offset[:,2] = -dz
        angles,proof = turn(ik,legs,origin,offset,yaw)
        body = b["arms"].astype(float)
        body[:,ik.cols] = angles
        body[:,waist] = np.where(yaw!=0.,np.clip(body[:,waist]-np.array(proof["scale"])*counter*yaw,
                                                   low,high),body[:,waist])
        save("turn%02d"%i,b,body,proof,dict(start_s=float(begin),retract_m=retract,
                                           requested_rad=sign*rad,waist_fraction=counter))
    print(clip,"turn_rad",[round(r["max_yaw_rad"],2) for k,r in meta["support_ik"].items()
                         if k.startswith("turn")],flush=True)
    return result,names,meta


def main(assets,records,output,history,pick,seed):
    picks = {k:v for k,*v in pick}
    assert len(picks)==len(pick)==6
    def recipe(*args):
        return propose(picks,*args)
    run_proposals(assets,records,history,output,seed,recipe,__doc__,early_ramp=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets","records","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--history",nargs=2,type=Path,action="append",required=True)
    p.add_argument("--pick",nargs=4,action="append",required=True,
                   metavar=("CLIP","JOB","VARIANT","OBSTRUCTED_SIDE"))
    p.add_argument("--seed",type=int,required=True)
    main(**vars(p.parse_args()))
