"""Change the elbow route while preserving the loaded wrist target.

Use a free execution with sustained contact. Sample the one redundant arm
coordinate on both sides of the current posture. During a terminal hold
change only the loaded section before the stationary preview. Otherwise
change the first part of the lift and blend back to the original command.
Limit the added joint speed, respect existing command bounds and check
the wrist again on the interpolated trajectory. This only proposes cues.
It neither moves the object nor assumes that the executed wrist is fixed.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
import ssik

from .carry_refinement import fade
from .coupled_patch import run_proposals
from .grip_clock import measured_grip
from .reference_diagnostics import RegisteredModel, digest
from .response_basis import source
from .ssik_arms import chain, local_pose
from .ssik_sequence import frame_error

LOCKS = np.array([-.18, -.09, -.04, .04, .09, .18])


def lock_curve(m, side, names, t, q, obj, lift, clock):
    arm, cols, limits = chain(m, side, names)
    wrist = m.m.body(side+"_wrist_yaw_link").id
    elbow = m.m.body(side+"_elbow_link").id
    torso = m.m.body("torso_link").id
    dofs = [m.m.jnt_dofadr[m.m.joint(names[j-7]).id] for j in cols]
    begin = lift+.06
    if clock is None:
        u = fade((t-begin)/.48)*fade((begin+1.55-t)/.53)
    else:
        assert clock[-1] > begin+.25 and np.all(np.diff(clock)>=-1.e-6)
        u = fade((t-begin)/min(.82, clock[-1]-begin-.08))
        # The diagnostic sampler cannot read past the last frozen preview.
        u *= fade((clock[-1]+.5-t)/.41)
    ids = np.flatnonzero(u>0)
    assert len(ids)>=5
    measured, direction, axis_score = [], [], []
    for i in ids:
        m.pose(q[i], obj[i], names, collisions=False)
        goal = local_pose(m, side)
        assert np.max(abs(arm.fk(q[i, cols])-goal)) < 1.e-5
        measured.append(goal)
        J = np.zeros((6, m.m.nv))
        mj.mj_jacBody(m.m,m.d,J[:3],J[3:],wrist)
        v = np.linalg.svd(J[:,dofs],full_matrices=True)[2][-1]
        v = v/abs(v).max()
        if direction and np.dot(direction[-1],v)<0:
            v = -v
        direction.append(v)
        mj.mj_jacBody(m.m,m.d,J[:3],None,elbow)
        lateral = m.d.xmat[torso].reshape(3,3)[:,1]*(1 if side=="left" else -1)
        axis_score.append(u[i]*lateral@J[:3,dofs]@v)
    tangent = np.array(direction)*(-1 if sum(axis_score)<0 else 1)
    raw = np.zeros((len(LOCKS),len(t),7))
    hits = np.zeros(len(LOCKS),int)
    pivots = []
    for i, goal, v in zip(ids, measured, tangent):
        x = q[i, cols]
        pivot = int(np.argmax(abs(v)))
        pivots.append(pivot)
        target = LOCKS*u[i]
        sample = x[pivot] + v[pivot]*target
        ok = np.flatnonzero((sample>=limits[pivot,0]) & (sample<=limits[pivot,1]))
        if not len(ok):
            continue
        solutions = arm.solve(goal, lock_idx=pivot, lock_samples=sample[ok],
                              q_seed=np.clip(x,*limits.T), respect_limits=True,
                              allow_rescue=False)
        keep = np.full(len(LOCKS),np.inf)
        for candidate in solutions:
            y = np.asarray(candidate.q)
            step = y-x
            if not np.isfinite(y).all() or np.max(abs(step))>.29:
                continue
            j = int(np.argmin(abs(y[pivot]-sample)))
            if abs(y[pivot]-sample[j])>1.e-5:
                continue
            err = np.linalg.norm(step-target[j]*v)
            if err>=keep[j] or err>.115 or np.max(abs(arm.fk(y)-goal))>1.e-5:
                continue
            raw[j,i],keep[j] = step,err
        hits += np.isfinite(keep)
    meta = dict(side=side, solver=str(arm.solver_name), start_s=float(t[ids[0]]),
                end_s=float(t[ids[-1]]), pivots=pivots, samples=len(ids), trials=[])
    return cols, limits, raw, hits, meta


def constrained_curve(m, names, side, cols, limits, q, obj, base, proposal, active):
    # A normalized Gaussian interpolation fills omitted points. Preserve
    # zero corrections at both ends, then shrink the whole curve if needed.
    has = np.max(abs(proposal),axis=-1)>1.e-7
    weight = gaussian_filter1d(has.astype(float),1.15)
    y = gaussian_filter1d(proposal,1.15,axis=0)/np.maximum(.60,weight[:,None])
    y[~active] = 0.
    nominal = q[:,cols]
    lower = np.maximum(limits[:,0]-nominal, -.39999-base[:,cols-7])
    upper = np.minimum(limits[:,1]-nominal,  .39999-base[:,cols-7])
    assert np.max(lower)<.0011 and np.min(upper)>-.0011
    y = np.clip(y,np.minimum(0.,lower),np.maximum(0.,upper))
    # Bound both the step and the discrete acceleration added by the arc.
    amount = min(1., .030/max(1.e-9,np.max(abs(np.diff(y,axis=0)))),
                  .010/max(1.e-9,np.max(abs(np.diff(y,n=2,axis=0)))))
    idx = np.flatnonzero(active)
    tests = []
    for i in range(max(idx[0]-1,0),min(len(q),idx[-1]+2)):
        for a in (0.,.5):
            j = min(i+1,len(q)-1)
            x = q[i].copy()
            x[7:] += a*(q[j,7:]-q[i,7:])
            m.pose(x,obj[i],names,collisions=False)
            tests.append((i, x, (1.-a)*y[i]+a*y[j], local_pose(m,side)))
    # Interpolation is verified by independent FK, including skipped IK
    # nodes, clamped joints and half steps between 30 Hz reference samples.
    for _ in range(12):
        ep = er = 0.
        for i,x,step,goal in tests:
            after = x.copy()
            after[cols] += amount*step
            m.pose(after,obj[i],names,collisions=False)
            p,r = frame_error(local_pose(m,side),goal)
            ep,er = max(ep,float(p)),max(er,float(r))
        if ep<.002 and er<.012:
            break
        amount *= min(.84,.00185/ep if ep else 1.,.011/er if er else 1.)
    else:
        raise ValueError("Cannot hold wrist within bounds")
    out = y*amount
    return out,dict(retained_fraction=float(amount), peak_mm=ep*1.e3, peak_rad=er,
                    change_rad=float(np.max(abs(out))), checks=len(tests),
                    added_speed_rad_s=float(30*np.max(abs(np.diff(out,axis=0)))))


def propose(picks, refs, c, records, manifest, blocks, limits):
    clip = c["clip"]
    job, variant = picks[clip]
    b, = [x for x in blocks if x["root"]==job and x["variant"]==variant]
    parent, spec = source(b)
    assert not (parent.get("initial_placement") or parent.get("initial_stance"))
    assert any(e["full_event"] for r,e in b["cases"])
    m = RegisteredModel(refs,c)
    t,q,obj,names = m.load()
    assert names==b["names"] and spec["timing"]==measured_grip(records,manifest,c,t,obj)
    base = b["arms"].astype(float)
    q = q.astype(float)
    q[:,7:36] += base
    clock = spec["settle_time_s"].get(variant)
    held = any(r["end_mechanism"] and r["complete_episode"] and r["carry_joint"]>=.8
               and not r["end_supported_target"] for r,e in b["cases"])
    assert clock is None or held
    lift = t[spec["timing"]["first_lift_frame"]]
    info = dict(clip=clip, source=job, source_variant=variant, active_hands=c["active_hands"],
                prior_bank_sha256=parent["command_bank_sha256"], timing=spec["timing"],
                stage="path", ssik_version=ssik.__version__, arms=[], support_ik={},
                parameters={}, settle_time_s={}, examples=[r["data_sha256"] for r,e in b["cases"]])
    candidates = np.repeat(base[None],len(LOCKS),axis=0)
    for side in c["active_hands"]:
        cols,limits,raw,hits,meta = lock_curve(m,side,names,t,q,obj,lift,clock)
        active = (t>=meta["start_s"]) & (t<=meta["end_s"])
        for j,angle in enumerate(LOCKS):
            change, proof = constrained_curve(m,names,side,cols,limits,q,obj,base,raw[j],active)
            candidates[j][:,cols-7] += change
            meta["trials"].append(dict(lock_rad=float(angle), solved=int(hits[j]), **proof))
        info["arms"].append(meta)
        print(clip,side,[round(w["change_rad"],4) for w in meta["trials"]],flush=True)
    choices = {}
    def keep(tag, donor, angle, a, h):
        assert np.max(abs(a))<=.400001 and np.isfinite(a).all()
        info["parameters"][tag] = dict(lock_rad=angle)
        info["support_ik"][tag] = spec["support_ik"][donor]
        if donor in spec["settle_time_s"]:
            info["settle_time_s"][tag] = spec["settle_time_s"][donor]
        choices[tag] = a.copy(),h.copy()
    keep("control","control",None,np.zeros_like(base),np.zeros_like(b["hands"]))
    keep("parent",variant,0.,base,b["hands"])
    for j,angle in enumerate(LOCKS):
        delta = candidates[j]
        np.testing.assert_array_equal(delta[t<=lift],base[t<=lift])
        keep("lock%02d"%j,variant,float(angle),delta,b["hands"])
    assert len({v.tobytes() for v,_ in choices.values()})==len(choices)
    return choices,names,info


def main(assets, records, output, history, pick, seed):
    picks = {clip:(job,label) for clip,job,label in pick}
    assert len(picks)==len(pick)==6
    def recipe(*args):
        return propose(picks,*args)
    run_proposals(assets,records,history,output,seed,recipe,__doc__,pairs=2,early_ramp=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets","records","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--history",type=Path,nargs=2,action="append",required=True)
    p.add_argument("--pick",nargs=3,action="append",required=True,metavar=("CLIP","JOB","VARIANT"))
    p.add_argument("--seed",type=int,required=True)
    main(**vars(p.parse_args()))
