"""Separate an obstructed carry from a failed contact and a moving ending.

Use repeated, free-body measurements to predict where the payload loses its
clearance relative to the pelvis. Test ankle-preserving cues, a compensating
arm reach and their combination on the same grip. On a bimanual lift,
compare changes in hand span with changes of the motor reference. On an
unobstructed hold isolate settling and residual position bias. Neither the
robot nor the object is repositioned. Only a new rollout measures behavior.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .bounded_refinement import matrices, solve
from .carry_refinement import clamp_vec, fade, smooth
from .contact_score import load_episode
from .coupled_patch import run_proposals
from .execution_refinement import hold_clock
from .finger_command_study import fingers
from .grip_clock import measured_grip
from .reference_diagnostics import RegisteredModel, digest
from .support_ik import SupportIK


def select(selection, clip, pool, screens):
    """Select by worst repeat before a two-repeat mean. Never drop a miss."""
    ranks = selection["clips"][clip]["ranking"]

    def score(v):
        book = ranks[v]
        metrics = []
        for r,e in pool[v]["cases"]:
            s = screens[r["data_sha256"]]
            gap = s["geometry"]["max_depth_mm"][0]
            near = r["carry_joint"]
            load = min(3., e["longest_event_s"])
            useful = int(e["full_event"]) + r["complete_episode"] + 1.7 * near + .7 * load
            value = (useful + .5 * r["carry_contact"] - .006 * gap
                     - 1.1 * min(1., r["end_error_m"]/.22) + .45 * e["mean_patch_recall"]
                     + .32 * min(e["all_required_patches_during_carry_s"], 1.5)
                     + 2. * (r["all_pass"] and e["full_event"]) + .8 * (gap == 0.))
            metrics.append(value)
        return (book["eligible"], .6 * min(metrics) + .4 * np.mean(metrics), v)
    return max((v for v in ranks if v != "control"), key=score)


def displacement(t, q, b, lift, end):
    """Median common body displacement with respect to the original motion."""
    positions = []
    for r,_ in b["cases"]:
        z = load_episode(b["path"],r)
        ix = np.argmin(abs(t[:,None]-z["time"]),axis=1)
        ok = (t>=lift+.45) & (t<=min(end,lift+2.1,z["time"][-1]))
        if ok.any():
            positions.append(np.median(z["qpos"][ix[ok],:3]-q[ok,:3],axis=0))
    if not positions:
        raise ValueError("No body samples in the loaded interval")
    raw = np.median(positions, axis=0)
    direction = raw.copy()
    direction[2] = 0.
    norm = np.linalg.norm(direction)
    if norm < .010:
        raise ValueError("Insufficient drift evidence for a stance correction")
    return raw, direction/norm


def preshift(ik, initial):
    """Recover, then independently check, the incumbent support plan."""
    measured = ik.fk(initial[:,ik.order].reshape(-1,6))[0]
    prior = (ik.P-measured).reshape(-1,2,3).mean(1) @ ik.model.R.T
    prior[~initial.any(axis=1)] = 0.
    ik.verify(initial, prior)
    return prior


def fit_arm(t, q, m, cols, names, command, sources, target_shift, delay, read,
            clock, motion_gain, spread, carry, clearance, factor, pads):
    """Fit the remaining world correction using the actual moving-arm Jacobian."""
    close,lift,end = clock
    joints = [m.m.joint(names[j]).id for j in cols]
    low, high = m.m.jnt_range[joints].T
    ctrl = command[:,cols]
    actual = q[:,7+cols] + ctrl
    n, d = len(t), len(cols)
    cap = .32 * fade((t-.12)/.35)[:,None]
    lo = np.maximum(np.maximum(low-actual, -.399-ctrl), -cap)
    hi = np.minimum(np.minimum(high-actual, .399-ctrl), cap)
    assert lo.max() <= .0011 and hi.min() >= -.0011
    Q, g = np.zeros((n,d,d)), np.zeros((n,d))
    def add(J, y, weight):
        A = J.reshape(n,-1,d)
        w = np.asarray(weight)**2 / len(sources)
        w = np.broadcast_to(w,(n,))[:,None,None]
        Q[:] += w * (A.transpose(0,2,1) @ A)
        if y is not None:
            g[:] += w[:,:,0] * np.einsum('ntd,nt->nd', A, y.reshape(n,-1))

    ramp = fade((t-lift+.04)/.47)
    close_gate = fade((t-close+.58)/.43)
    keep = fade((end+.67-t)/.6) if end < t[-1]-.40 else np.ones(len(t))
    for P,E,W,R,B,U,held,valid,walls in sources:
        active = valid & held & (t >= lift-.08) & (t <= end+.03)
        ok = active & (np.linalg.norm(U,axis=1) < .175)
        rel = smooth(ok.astype(float),2.8)
        path = smooth(U*ok[:,None],2.8) / np.maximum(.2,rel[:,None])
        path = clamp_vec(path,.108) * rel[:,None] * ramp[:,None]
        target = carry*path - target_shift * motion_gain
        if spread:
            assert P.shape[1]==2
            # Fit the demonstrated load-bearing pads before the prop starts
            # slipping away. Do not follow a detached object or a tipped bin.
            near = valid & (t>=close-.07) & (t<=lift+.18)
            bias = np.median(E[near], axis=0)
            weights = np.r_[.6,.28,.28,.28,.95,.95,.95][None,:,None]
            weights = np.broadcast_to(weights, bias.shape).copy()
            weights[:,4:] += 2. * pads[:,:,None]
            correction = clamp_vec(bias,.085)
            offset = (correction[0]-correction[1]) * .5
            goal = np.stack([offset,-offset])*spread + .36*correction.mean(0)
            gate = (close_gate*keep)[:,None,None,None]
            y = goal[None]*gate + target[:,None,None,:]
            add(P*weights[None,...,None], y*weights[None], .6)
            add(P[:,0]-P[:,1], y[:,0]-y[:,1], .82)
        else:
            add(B, np.broadcast_to(target[:,None,:], B.shape[:-1]), .9)
            add(W, np.broadcast_to(target[:,None,:], W.shape[:-1]), .7)
        add(R, None, .095)
    walls = [v for s in sources for v in s[-1]]
    step, proof = solve(t,read,delay,np.minimum(0.,lo),np.maximum(0.,hi),
                        Q,g,walls,clearance,factor)
    out = command.copy()
    out[:,cols] += step
    return out, proof

def idle_clearance(t,q,names,m,b,scores,sides):
    """Make an alternate path when pushing the idle hand inward traps it.

    Use the measured room normal, and the direction out from the shoulder
    line. Only change the free arm. Its surface may have to go around the
    corner even when the shortest separation itself points at the thigh.
    """
    if len(sides)!=1:
        return None
    free, = sorted({"right","left"}-set(sides))
    links = [free+"_"+n+"_link" for n in ("hand_index_1","hand_thumb_2","wrist_yaw")]
    hits = []
    for r,_ in b["cases"]:
        h = scores[r["data_sha256"]]["geometry"]["unwanted"]
        if h and h["category"]=="robot_room" and any(v.startswith(free+"_hand_") for v in h["bodies"]):
            hits.append((r,h))
    if len(hits)*2 < len(b["cases"]):
        return None
    r,h = max(hits,key=lambda p:p[1]["depth_m"])
    raw = load_episode(b["path"],r)
    index = [7+raw["joint_names"].tolist().index(v) for v in names]
    k = int(np.argmin(abs(raw["time"]-h["time_s"])))
    # Set the exact state from the collision audit before measuring normals.
    m.pose(np.r_[raw["qpos"][k,:7],raw["qpos"][k,index]],raw["object_pose_wxyz"][k],names)
    pair = {m.m.geom(v).id for v in h["geoms"]}
    hit, = sorted((x for x in m.d.contact if set(x.geom)==pair),key=lambda x:x.dist)[:1]
    normal = m.R@hit.frame[:3]*(1 if m.kinds[hit.geom[0]]=="room" else -1)
    side = lambda s:m.d.xpos[m.m.body(s+"_shoulder_pitch_link").id]
    lateral = m.R@(side(free)-side(sides[0]))
    lateral[2] = 0.
    lateral -= lateral.dot(normal)*normal
    if np.linalg.norm(lateral)<.025:
        return None
    lateral /= np.linalg.norm(lateral)
    cols = np.array([i for i,v in enumerate(names[:29]) if v.startswith(free+"_") and
                     any(s in v for s in ("shoulder","wrist","elbow"))])
    jids = [m.m.joint(names[j]).id for j in cols]
    dofs = m.m.jnt_dofadr[jids]
    J = np.zeros((len(t),len(links),3,len(cols)))
    for i in np.flatnonzero(abs(t-h["time_s"])<1.5):
        k = int(np.argmin(abs(raw["time"]-t[i])))
        m.pose(np.r_[raw["qpos"][k,:7],raw["qpos"][k,index]],raw["object_pose_wxyz"][k],names)
        for l,link in enumerate(links):
            mat = np.zeros((3,m.m.nv))
            mj.mj_jacBody(m.m,m.d,mat,None,m.m.body(link).id)
            J[i,l] = m.R @ mat[:,dofs]
    A = J.reshape(len(t),-1,len(cols))
    Q = A.transpose(0,2,1) @ A
    offset = b["arms"][:,cols]
    lo,hi = m.m.jnt_range[jids].T
    cap = .28*fade((t-.11)/.36)[:,None]
    lower = np.maximum(-cap,np.maximum(lo-q[:,7+cols],-.399)-offset)
    upper = np.minimum(cap,np.minimum(hi-q[:,7+cols],.399)-offset)

    def make(dist,lateral_m,lead,width):
        ramp = fade((width*1.34-abs(t-h["time_s"]))/(width*.68))
        delta = dist*normal+lateral_m*lateral
        desired = ramp[:,None]*np.tile(delta,len(links))
        g = np.einsum("nkd,nk->nd",A,desired)
        step,info = solve(t,None,lead,np.minimum(0.,lower),np.maximum(0.,upper),Q,g,[],0.,0.)
        a = b["arms"].astype(float)
        a[:,cols] += step
        return a,dict(fit=info,normal=normal.tolist(),lateral=lateral.tolist(),
                      sample=r["data_sha256"],event_s=h["time_s"],normal_m=dist,
                      lateral_m=lateral_m,lead_s=lead,width_s=width)
    return make


def propose(review, scores, refs, c, records, manifest, blocks, limits):
    m = RegisteredModel(refs,c)
    t, q, obj, names = m.load()
    pool = {v["variant"]:v for v in blocks}
    clip = c["clip"]
    assert len(pool)==len(blocks) and all(v["names"]==names for v in blocks)
    leader = select(review,clip,pool,scores)
    b = pool[leader]
    doc = json.loads((b["path"]/"report.json").read_text())
    path = Path(doc["study"]["command_bank"]["path"])
    assert digest(path)==doc["command_bank_sha256"]==review["source_bank_sha256"]
    prior, = [v for v in json.loads(path.read_text())["clips"] if v["clip"]==clip]
    assert prior["timing"]==measured_grip(records,manifest,c,t,obj)
    with np.load(records/(clip+".npz"),allow_pickle=False) as src:
        record = dict(src)
    with np.load(refs/c["reference"],allow_pickle=False) as src:
        drive = src["finger_joint_positions"].astype(float)
        assert src["finger_joint_names"].tolist()==names[29:]==limits["names"]

    source = b["arms"].astype(float)
    fingers_in = b["hands"].astype(float)
    hard = m.m.jnt_range[[m.m.joint(v).id for v in names]]
    cols = np.array([i for i,k in enumerate(names[:29])
                     if any(v in k for v in ("shoulder","elbow","wrist"))])
    rows = [v for v in scores.values() if v["clip"]==clip]
    sources,pads,clock,provenance = matrices(m,c,t,q,obj,names,record,b,cols,prior,rows)
    close,lift,end = clock
    ik = SupportIK(m,q,obj,names)
    legs = ik.cols
    lower,upper = [np.array(limits[k]) for k in ("lower","upper")]
    parent_read = prior["settle_time_s"].get(leader)
    stage = prior["stage"]
    header = dict(clip=clip, source=b["root"], source_variant=leader, stage=stage,
                  active_hands=c["active_hands"], timing=prior["timing"], evidence=provenance,
                  parameters={}, settle_time_s={}, support_ik={})
    out = {}

    def save(label, a, h, proof, read, params):
        assert np.isfinite(a).all() and np.isfinite(h).all()
        assert abs(a).max()<=.400001 and abs(h).max()<=.401
        assert not a[:4].any() and not h[:31].any()
        assert (q[:,7:36]+a >= hard[:29,0]-.0011).all()
        assert (q[:,7:36]+a <= hard[:29,1]+.0011).all()
        assert (drive+h >= hard[29:,0]-1.e-6).all() and (drive+h <= hard[29:,1]+1.e-6).all()
        if read is not None:
            assert not a[prior["timing"]["first_lift_frame"]-1:,legs].any()
            header["settle_time_s"][label] = list(read)
        header["support_ik"][label] = proof
        header["parameters"][label] = params
        out[label] = (a,h)

    for label, old in [("control","control"),("parent",leader)]:
        save(label,pool[old]["arms"],pool[old]["hands"],prior["support_ik"][old],
             prior["settle_time_s"].get(old),None)

    def motor_update(change):
        # Bound changed channels only. Off-contact neutral fingers may
        # already lie on a physical stop outside the soft target interval.
        residual = fingers_in + change
        affected = (abs(change)>1.e-8)
        clipped = np.clip(drive+np.clip(residual,-.399,.399),lower,upper)-drive
        update = np.where(affected,clipped,fingers_in)
        assert not (affected & ((drive+update<lower-1.e-7)|(drive+update>upper+1.e-7))).any()
        return update

    alternate = idle_clearance(t,q,names,m,b,scores,c["active_hands"]) if stage=="path" else None
    if alternate is not None:
        # Compare narrow and wider free-hand detours over two time windows.
        for i,(dist,lateral,delay,width) in enumerate((
                (.024,.024,.12,.75),(.044,.035,.12,.75),(.063,.052,.12,.75),
                (.077,.075,.12,.75),(.048,.082,.10,.75),(.066,.11,.12,.75),
                (.04,.070,.0,.95),(.042,.068,.23,1.),(.052,.040,.26,.75),
                (.022,.067,.13,.75),(.085,.100,.18,.93),(.061,.08,.06,1.04),
                (.028,.095,.05,.85),(.052,.069,.12,.55))):
            a,info = alternate(dist,lateral,delay,width)
            save("test%02d"%i,a,fingers_in,prior["support_ik"][leader],parent_read,info)
        return out,names,header
    if stage=="path":
        # Factor the position cue and the ending. Keep measured acquisition
        # intact. A tighter sweep around an already good hold is sufficient.
        assert parent_read is not None and not source[:,legs].any()
        u = np.asarray(parent_read)
        duration = t[-1]-t[np.flatnonzero(u<u[-1]-1.e-6)[-1]+1]
        tail = t[-1]-u[-1]
        for i,(gain,dq,da,w) in enumerate((
                (.34,0.,0.,0.),(.76,0.,0.,0.),(-.30,0.,0.,0.),(0.,0.,0.,1.),
                (0.,-.12,0.,.15),(0.,.14,.08,.15),(0.,.18,.16,1.),(.65,.19,.20,.25),
                (.50,.07,-.05,1.),(.63,-.08,.12,.10),(.40,.18,.03,.10),
                (.42,0.,0.,.8),(.82,0.,0.,.7),(.50,.20,.15,1.5))):
            read = u
            if dq or da:
                quiet = np.clip(duration+dq,.73,min(1.23,t[-1]-lift-.87))
                anchor = np.clip(tail+da,.015,quiet-.03)
                read = hold_clock(t,lift,quiet,anchor,1.30)
            a,receipt = fit_arm(t,q,m,cols,names,source,sources,np.zeros((len(t),3)),
                        .115,read,clock,0.,0.,gain,.015,w,pads)
            save("test%02d"%i,a,fingers_in,prior["support_ik"][leader],read,
                 dict(carry=gain,quiet_delta=dq,anchor_delta=da,clearance_penalty=w,fit=receipt))
    else:
        assert parent_read is None
        drift,direction = displacement(t,q,b,lift,end)
        baseline = preshift(ik,source[:,legs])
        header.update(drift_m=drift.tolist(), direction=direction.tolist())
        if stage=="route":
            # Select timing and magnitude from the measured loaded interval.
            # Factor the arm correction against a leg-only control.
            trials = [(dist,lead,preserve,carry,0.,0.,wall) for dist,lead,preserve,carry,wall in (
                    (.40,.12,0.,0.,0.),(.86,.12,0.,0.,0.),(1.18,.12,0.,0.,0.),
                    (.86,.12,.76,.32,.20),(.86,.12,1.,.72,.4),(.86,-.20,.84,.65,.5),
                    (.90,.35,.65,.5,.3),(1.2,.24,.78,.60,.18),(1.25,.11,.94,.88,.28),
                    (1.08,.12,.56,.32,0.),(.68,-.02,.50,0.,.8),(.40,-.1,.64,.34,.42),
                    (.90,.21,.62,.25,1.6),(0.,0.,0.,.7,.6))]
        else:
            assert stage=="patch" and len(c["active_hands"])==2
            trials = [(dist,.10,.64,.2,span,bend,wall) for dist,span,bend,wall in (
                    (0.,0.,.20,0.),(0.,0.,-.13,0.),(0.,.5,.18,0.),(0.,.9,.08,.15),
                    (.42,.64,.22,0.),(.88,.63,.18,.2),(.55,.2,.21,.12),(.76,0.,.16,.12),
                    (.83,.42,-.10,.18),(.54,.52,0.,.5),(0.,.42,.25,.5),
                    (0.,.93,.26,0.),(.95,.73,.24,0.),(.56,.72,-.07,0.))]
        for i,(dist,lead,preserve,carry,span,bend,wall) in enumerate(trials):
            size = min(.142,dist*np.linalg.norm(drift[:2]))
            motion = fade((t-lift+lead)/.72)
            if stage=="patch":
                # The first loss happens at load transfer. Restore the
                # original gait before the later step onto the support.
                # Extending a squat through placement can force one knee
                # out of range even for a very small displacement.
                motion *= fade((min(end,lift+2.55)-t)/.94)
            elif end<t[-1]-.5:
                motion *= fade((end+1.-t)/1.05)
            shift = motion[:,None]*(-direction*size-np.array([0.,0.,.28*size]))
            a = source.copy()
            proof = prior["support_ik"][leader]
            if dist:
                delta,proof = ik.solve(shift,base_shift=baseline,reset_frames=4)
                a[:,legs] = delta
                shift *= proof["scale"]
            fit = None
            if any((preserve,carry,span,wall)):
                a,fit = fit_arm(t,q,m,cols,names,a,sources,shift,.115,None,clock,
                                 preserve,span,carry,.016,wall,pads)
            h = fingers_in
            if bend:
                # Compare stronger and weaker curl of the actual load pads.
                # Preserve the approach and fade out on the original release.
                load = fade((t-close+.235)/.29)
                if end<t[-1]-.4:
                    load *= fade((end+.29-t)/.36)
                weights = .24+.76*pads/np.maximum(.1,pads.max(axis=1,keepdims=True))
                bend_delta = fingers(load[:,None]*weights.ravel()[None]*bend,t,c["active_hands"],names[29:])
                h = motor_update(bend_delta)
            save("test%02d"%i,a,h,proof,None,dict(dist=dist,lead=lead,arm=preserve,
                 carry=carry,span=span,bend=bend,wall=wall,fit=fit,
                 planned_delta_mm=float(np.max(np.linalg.norm(shift,axis=1))*1000)))
    return out,names,header

def main(assets,records,output,history,screen,selection,seed):
    assert len(history)==1
    job, events = history[0]
    review = json.loads(selection.read_text())
    assert review["job"]==job.name
    assert review["score_sha256"]==digest(job/"audit/scores.json")
    assert review["events_sha256"]==digest(events) and review["screen_sha256"]==digest(screen)
    doc = json.loads(screen.read_text())
    assert doc["complete"] and doc["dense_geometry"]
    rows = {r["sha256"]:r for r in doc["cases"] if r["job"]==job.name}
    def recipe(*args):
        return propose(review,rows,*args)
    run_proposals(assets,records,history,output,seed,recipe,__doc__,early_ramp=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("assets","records","output"):
        parser.add_argument(k,type=Path)
    parser.add_argument("--history",nargs=2,type=Path,action="append",required=True)
    parser.add_argument("--screen",type=Path,required=True)
    parser.add_argument("--selection",type=Path,required=True)
    parser.add_argument("--seed",type=int,required=True)
    main(**vars(parser.parse_args()))
