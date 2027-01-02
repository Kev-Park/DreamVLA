"""Fit smooth arm cues with the remaining joint travel inside the solve.

Use repeated unrestrained execution as the linearization point. The variables
are commanded offsets in reference time. Residuals live in execution time and
are evaluated through the preview mapping. This is an offline local predictor.
Only a fresh free rollout establishes contact, balance or transport.
"""
from pathlib import Path
import argparse
import json

import mujoco as mj
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .carry_refinement import fade, smooth, clamp_vec, wrist_targets
from .contact_score import hand_body, load_episode
from .coupled_patch import run_proposals
from .grip_clock import measured_grip
from .reference_diagnostics import RegisteredModel, digest


def solve(t, clock, lead, lo, hi, Q, g, walls, margin, strength):
    """Bounded quadratic fit with one-sided distance penalties.

    Evaluate the joint shift at the command sample expected to produce the
    observed movement. Accumulate its gradient back through the same linear
    interpolation. Flat sections of a hold share a variable automatically.
    """
    n, d = lo.shape
    assert hi.shape == (n,d) and lo.max() <= 0. <= hi.min()
    read = t if clock is None else np.asarray(clock)
    assert (np.diff(read) >= -1.e-8).all()
    idx = np.interp(np.interp(t - lead, t, read), t, np.arange(n))
    a = np.minimum(idx.astype(int), n-2)
    w = (idx-a)[:,None]
    if walls:
        ids = np.array([v[0] for v in walls], int)
        jac = np.stack([v[1] for v in walls])
        dist, gain = np.array([v[2:] for v in walls]).T
        target = np.minimum(.135, margin - dist)
    def loss(z):
        D = z.reshape(n, d)
        command = (1.-w) * D[a] + w * D[a+1]
        jac_x = np.einsum("nij,nj->ni", Q, command)
        cost = np.sum(command * (.5 * jac_x - g))
        grad = jac_x - g
        if walls and strength > 0.:
            err = np.minimum(0., np.einsum("ij,ij->i", jac, command[ids]) - target)
            weight = gain * strength * err
            cost += .5 * weight.dot(err)
            np.add.at(grad, ids, weight[:,None]*jac)
        u, v = np.diff(D, axis=0), np.diff(D, n=2, axis=0)
        # Penalties are on changes to the parent, not its recorded velocity.
        cost += .5 * (.004 * (D*D).sum() + .031 * (u*u).sum() + .23 * (v*v).sum())
        jacobian = .004 * D
        jacobian[:-1] -= .031 * u
        jacobian[1:] += .031 * u
        jacobian[:-2] += .23 * v
        jacobian[1:-1] -= .46 * v
        jacobian[2:] += .23 * v
        np.add.at(jacobian, a, (1.-w)*grad)
        np.add.at(jacobian, a+1, w*grad)
        return cost, jacobian.ravel()
    zeros = np.zeros(n*d)
    baseline = loss(zeros)[0]
    opt = minimize(loss, zeros, jac=True, method="L-BFGS-B",
                   bounds=np.stack([lo.ravel(),hi.ravel()],axis=1),
                   options={"ftol":1.e-9, "gtol":3.e-6, "maxiter":800, "maxcor":16})
    assert np.isfinite(opt.x).all() and opt.fun <= baseline+1.e-7
    assert opt.status in (0,1), opt.message
    data = opt.x.reshape(n,d)
    assert (lo-1.e-6 <= data).all() and (data <= hi+1.e-6).all()
    # Count only genuinely requested changes that encountered the bound.
    active = (abs(data) > 1.e-5) & (np.minimum(hi-data, data-lo) < 1.e-6)
    grad = opt.jac.reshape(n,d)
    # At a hard limit a nonzero gradient can point out of the feasible
    # interval. Report the feasible projected step as an optimality check.
    projected = np.clip(data-grad, lo, hi)-data
    return data, dict(iterations=int(opt.nit), converged=bool(opt.success),
        projected_gradient=float(np.max(abs(projected))), termination=str(opt.message),
        decrease=float(baseline-opt.fun), max_step_rad=float(abs(data).max()),
        at_limit=int(active.sum()), max_change_per_frame=float(abs(np.diff(data,axis=0)).max()))


def matrices(m,c,t,q,obj,names,record,b,cols,prior,source_rows):
    """Collect material-point Jacobians and repeat-specific task errors."""
    timing = prior["timing"]
    lift = t[timing["first_lift_frame"]]
    close = t[timing["closure_frame"]]
    active = c["active_hands"]
    n, d = len(t), len(cols)
    dofs = m.m.jnt_dofadr[[m.m.joint(names[j]).id for j in cols]]
    hands = [m.m.body(s+"_wrist_yaw_link").id for s in active]
    digits = [[m.m.body(s+"_hand_"+v+"_link").id for v in
              ("thumb_2","index_1","middle_1")] for s in active]
    pad_ids = [[record["body_names"].tolist().index(m.m.body(i).name) for i in row] for row in digits]
    phase = record["carry"].astype(bool)
    end = t[np.flatnonzero(phase)[-1]]
    pads = record["contact_mask"][(t>close-.08)&(t<lift+.34)][:,pad_ids].mean(0)
    wrist, axes = wrist_targets(record,obj,active)
    # Identify potential conflicts across ALL sibling trials. Include close
    # non-contact poses for these pairs. Dense scoring checks every collider.
    evidence = set()
    for row in source_rows:
        x = row["geometry"]["unwanted"]
        if x:
            evidence.add(tuple(x["geoms"]))
    pairs = {tuple(m.m.geom(v).id for v in ids) for ids in evidence}
    sources = []
    collisions = {}
    blocked = {}
    H = len(hands)
    for r,e in b["cases"]:
        z = load_episode(b["path"],r)
        order = [7+z["joint_names"].tolist().index(v) for v in names]
        ii = np.argmin(abs(t[:,None]-z["time"]),axis=1)
        x = np.c_[z["qpos"][ii,:7],z["qpos"][ii][:,order]].astype(float)
        props = z["object_pose_wxyz"][ii].astype(float)
        forces = np.linalg.norm(z["object_hand_force"][ii],axis=-1).reshape(n,2,7)
        held = (forces[:,[int(k=="right") for k in active]].sum(-1) > .1).all(1)
        valid = t <= z["time"][-1]+.005
        P = np.zeros((n,H,7,3,d))
        E = np.zeros((n,H,7,3))
        W = np.zeros((n,H,3,d))
        R = np.zeros_like(W)
        payload = np.zeros((n,H,3,d))
        errors = np.zeros((n,3))
        walls = []
        for k in np.flatnonzero(valid):
            m.pose(x[k], props[k], names)
            def point_jac(link, pos):
                mat = np.zeros((3,m.m.nv))
                mj.mj_jac(m.m,m.d,mat,None,pos,int(link))
                return mat[:,dofs]
            live = props[k,:3]
            errors[k] = obj[k,:3] - live
            # Until departure, use object-local patches on the observed
            # support. Never replan to chase a dropped object in flight.
            u = fade(np.array([(t[k]-lift+.12)/.33]))[0]
            origin = (1.-u)*live + u*obj[k,:3]
            T = Rotation.from_quat(obj[k,[4,5,6,3]]).as_matrix()
            for j,link in enumerate(hands):
                J,A = np.zeros((2,3,m.m.nv))
                mj.mj_jacBody(m.m,m.d,J,A,link)
                W[k,j], R[k,j] = m.R@J[:,dofs], m.R@A[:,dofs]
                payload[k,j] = m.R@point_jac(link,m.R.T@(live-m.t))
                measured = m.d.xpos[link] + np.vstack([np.zeros(3),.105*np.eye(3)]) @ m.d.xmat[link].reshape(3,3).T
                actual = np.vstack([measured,m.d.xpos[digits[j]]])
                planned = wrist[k,j] + np.vstack([np.zeros(3),.105*np.eye(3)]) @ axes[k,j].T
                target = np.vstack([planned-obj[k,:3],record["object_local_xyz"][k,pad_ids[j]]@T.T]) + origin
                E[k,j] = target-actual@m.R.T-m.t
                for h,a in enumerate([link]*4+digits[j]):
                    P[k,j,h] = m.R@point_jac(a,actual[h])
            non_task = set(pairs)
            for hit in m.d.contact:
                a,bid = map(int,hit.geom)
                if not (m.enabled(a) and m.enabled(bid)) or hit.dist >= 0.:
                    continue
                keys = {m.kinds[v] for v in (a,bid)}
                bodies = [m.m.body(m.m.geom_bodyid[v]).name for v in (a,bid)]
                if "robot" not in keys or ("room" in keys and any("ankle" in v for v in bodies)):
                    continue
                if "object" in keys and any(hand_body(v,c) for v in bodies):
                    continue
                if (bid,a) not in non_task:
                    non_task.add((a,bid))
            for a,h in sorted(non_task):
                points = np.zeros(6)
                gap = mj.mj_geomDistance(m.m,m.d,a,h,.062,points)
                if gap > .060 or abs(gap) < 1.e-9:
                    continue
                u = (points[3:] - points[:3])/gap
                if not .98 < np.linalg.norm(u) < 1.02:
                    continue
                row = np.zeros(d)
                for geom, pos, direction in ((a,points[:3],-1.), (h,points[3:],1.)):
                    if m.kinds[geom] == "robot":
                        row += direction * u @ point_jac(m.m.geom_bodyid[geom],pos)
                    if m.kinds[geom] == "object" and held[k]:
                        row += direction * u @ np.mean([point_jac(j,pos) for j in hands],axis=0)
                pair = " / ".join(m.m.geom(v).name for v in (a,h))
                if np.linalg.norm(row) < .012:
                    blocked[pair] = min(blocked.get(pair, 60.), gap * 1.e3)
                    continue
                collisions[pair] = min(collisions.get(pair,60.), gap * 1.e3)
                walls.append((k, row, gap, 1./len(b["cases"])))
        sources.append((P,E,W,R,payload,errors,held,valid,walls))
    return sources, pads, (close,lift,end), dict(measured_min_mm=collisions,
       no_arm_leverage_mm=blocked, contact_duty=pads.tolist(),
       samples=[r["data_sha256"] for r,_ in b["cases"]])

def propose(selected, index, refs, c, records, manifest, blocks, limits):
    m = RegisteredModel(refs,c)
    t,q,obj,names = m.load()
    ref = selected["clips"][c["clip"]]
    pool = {b["variant"]:b for b in blocks}
    assert len(pool) == len(blocks)
    def preference(key):
        # Prefer a repeatable acquisition to a single long outlier.
        obs = pool[key]["cases"]
        return (sum(bool(e["full_event"]) for _,e in obs),
                min(e["longest_event_s"] for _,e in obs),
                np.mean([r["carry_joint"] for r,_ in obs]))
    leader = ref["mapping"]["first"]
    qualified = ref["ranking"][leader]["eligible"]
    if not qualified:
        leader = max((v for v in pool if v!="control"), key=preference)
    b = pool[leader]
    assert b["names"] == names and b["root"] == selected["job"]
    doc = json.loads((b["path"]/"report.json").read_text())
    where = Path(doc["study"]["command_bank"]["path"])
    assert digest(where) == doc["command_bank_sha256"] == selected["source_bank_sha256"]
    prior = next(v for v in json.loads(where.read_text())["clips"] if v["clip"] == c["clip"])
    assert prior["timing"] == measured_grip(records,manifest,c,t,obj)
    with np.load(records/(c["clip"]+".npz"), allow_pickle=False) as z:
        record = dict(z)
    cols = np.array([j for j,k in enumerate(names[:29])
                     if any(a in k for a in ("shoulder","elbow","wrist"))])
    assert len(cols)==14
    sources, pads, (close,lift,end), stats = matrices(
        m,c,t,q,obj,names,record,b,cols,prior,index[c["clip"]])
    stage = prior["stage"]
    dwell = (fade((t-close+.89)/.61)*fade((end+.16-t)/.55))[:,None,None,None]
    acquired = fade((t-lift+.06)/.47)
    d = len(cols)
    source = b["arms"].astype(float)
    actual = q[:,7+cols] + source[:,cols]
    low, high = m.m.jnt_range[[m.m.joint(names[j]).id for j in cols]].T
    # Only optimize within remaining travel. Projected offsets must obey
    # both the command budget and the physical joint limits from the asset.
    space = .31 * fade((t-.11)/.31)
    lower = np.maximum(np.maximum(-space[:,None],low-actual),-.399-source[:,cols])
    upper = np.minimum(np.minimum(space[:,None],high-actual),.399-source[:,cols])
    assert lower.max() < .0011 and upper.min() > -.0011
    lower,upper = np.minimum(0.,lower),np.maximum(0.,upper)
    lower[:4] = 0.
    upper[:4] = 0.
    clock = prior["settle_time_s"].get(leader)
    out = {}
    meta = dict(clip=c["clip"], stage=stage, source=b["root"], source_variant=leader,
                timing=prior["timing"], active_hands=c["active_hands"], evidence=stats,
                input_qualified=bool(qualified), support_ik={}, parameters={}, settle_time_s={})
    def keep(label, donor, command, parameters):
        assert np.isfinite(command).all() and abs(command).max() <= .400001 and not command[:4].any()
        move = q[:,7+cols] + command[:,cols]
        assert np.min(move-low)>-.0011 and np.max(move-high)<.0011
        if donor in prior["settle_time_s"]:
            meta["settle_time_s"][label] = prior["settle_time_s"][donor]
        meta["support_ik"][label] = prior["support_ik"][donor]
        meta["parameters"][label] = parameters
        out[label] = command, pool[donor]["hands"]
    keep("control", "control", pool["control"]["arms"], None)
    keep("parent", leader, source, None)
    # Use one family for the first unresolved condition. Scale factors are
    # independent of clip names, source slots and physical copies.
    if stage=="patch":
        # marker gain, hand-span weight, payload gain, buffer, penalty, time lead
        options = [(.43,0.,0.,.01,0.,.11), (.85,0.,0.,.01,0.,.11),
                   (.48,1.6,0.,.01,.25,.11), (.95,1.6,0.,.01,.25,.11),
                   (.59,3.2,0.,.01,.25,.11), (1.25,2.,0.,.01,.25,.11),
                   (.85,2.4,0.,.01,0.,.22), (.85,2.4,0.,.01,0.,.03),
                   (.28,3.6,0.,.02,.6,.12), (.72,2.4,0.,.03,.75,.12),
                   (1.,3.,0.,.024,.6,.2), (.42,1.3,0.,.01,.18,.24),
                   (.6,1.8,0.,.018,0.,.16), (.5,2.9,0.,.01,0.,.06)]
    else:
        # Vary the distance margin, timing and reliance on the hand-held
        # object's measured path. No commanded motion of the object itself.
        path = .75 if stage=="route" else .12
        options = [(0.,0.,carry,dist,k,lead) for carry,dist,k,lead in (
            (0.,.008,.5,.10),(0.,.018,1.,.10),(0.,.033,1.,.10),
            (0.,.052,1.4,.10),(0.,.022,2.,.20),(0.,.027,1.,.0),
            (path,.010,.5,.12),(path,.022,1.,.12),(path,.044,1.5,.12),
            (.45*path,.017,1.,.20),(1.4*path,.012,.6,.17),
            (.3*path,.034,1.,.04),(0.,.042,3.,.23),(0.,.014,3.5,.06))]
    strength_map = np.array([1.,.45,.45,.45,.8,.8,.8])[None,None,:,None]
    weights = np.broadcast_to(strength_map,(1,len(pads),7,1)).copy()
    weights[0,:,4:,0] += 1.3 * pads
    rows = [v for r in sources for v in r[-1]]
    for num,(gain,span,carry,margin,strength,lead) in enumerate(options):
        Q = np.zeros((len(t), d, d))
        g = np.zeros((len(t), d))
        def add(A, rhs, weight):
            B = A.reshape(len(t), -1, d)
            coef = float(weight)**2 / len(sources)
            Q[:] += coef * (B.transpose(0,2,1) @ B)
            if rhs is not None:
                g[:] += coef * np.einsum("nij,ni->nj",B,rhs.reshape(len(t),-1))
        for P,E,W,R,B,U,held,valid,_ in sources:
            if gain:
                # Decouple differential closure from common reach. A thumb
                # on the outside of a rim is not the demonstrated inside pad.
                fit = smooth(E,2.1)
                # Stop adapting the target after loss. Retain an estimate of
                # the pre-load bias rather than projecting onto the falling prop.
                good = valid & (t>=close-.20) & (t<=lift+.05)
                assert good.any()
                bias = np.median(fit[good],axis=0)
                reliability = smooth((held & valid).astype(float),3.1)
                use = (acquired * (1.-.65*reliability))[:,None,None,None]
                goal = clamp_vec((1.-use)*fit + use*bias, .11) * gain * dwell
                add(P * weights[...,None], goal * weights, .65)
                if len(c["active_hands"]) > 1 and span > 0.:
                    # Pairwise error cancels common translation. Include the
                    # loaded pad and wrist points, not just the wrist centers.
                    ids = [0,4,5,6]
                    left, right = P[:,0,ids],P[:,1,ids]
                    delta = goal[:,0,ids] - goal[:,1,ids]
                    add(left-right,delta,span*.36)
            else:
                # Preserve contact more strongly at the grasp. An idle arm
                # remains free to clear the room.
                lock = (.43+.84*fade((t-close+.39)/.3)*fade((lift+.48-t)/.4))
                add(W*lock[:,None,None,None],None,1.)
                add(R,None,.077)
                if carry:
                    valid_path = held & valid & (t>lift-.06) & (t<=end+.02)
                    valid_path &= np.linalg.norm(U,axis=1) < .23
                    norm = smooth(valid_path.astype(float),3.1)
                    goal = smooth(U*valid_path[:,None],3.1)/np.maximum(.15,norm[:,None])
                    target = carry * acquired[:,None] * clamp_vec(goal,.107)
                    add(B*norm[:,None,None,None],
                        np.broadcast_to((target*norm[:,None])[:,None,:],B.shape[:-1]),1.)
        x, evidence = solve(t,clock,lead,lower,upper,Q,g,rows,margin,strength)
        changed = source.copy()
        changed[:,cols] += x
        keep("bound%02d"%num, leader, changed, dict(patch=gain,span=span,carry=carry,
             margin_m=margin,penalty=strength,lead_s=lead,fit=evidence))
    return out,names,meta


def main(assets,records,output,history,screen,selection,seed):
    assert len(history)==1
    job = history[0][0]
    review = json.loads(selection.read_text())
    assert review["job"]==job.name and review["screen_sha256"]==digest(screen)
    assert review["score_sha256"]==digest(job/"audit/scores.json")
    assert review["events_sha256"]==digest(history[0][1])
    checks = json.loads(screen.read_text())
    assert checks["complete"] and checks["dense_geometry"]
    index = {key:[x for x in checks["cases"] if x["job"]==job.name and x["clip"]==key]
             for key in review["clips"]}
    def recipe(*args):
        return propose(review,index,*args)
    run_proposals(assets,records,history,output,seed,recipe,__doc__,early_ramp=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets","records","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--history",type=Path,nargs=2,action="append",required=True)
    parser.add_argument("--screen",type=Path,required=True)
    parser.add_argument("--selection",type=Path,required=True)
    parser.add_argument("--seed",type=int,required=True)
    main(**vars(parser.parse_args()))
