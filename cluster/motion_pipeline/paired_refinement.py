"""Simulation feedback for a fixed controller and independent pickup targets.

This is a bounded response-identification experiment inspired by SIMON's
execution feedback. The correction goes through the original G1 encoder. Only
the pre-encoder arm commands may vary. No policy, reward, contact solver,
object or reset is changed. Unsuccessful trajectories are calibration data,
never promoted to demonstrations. Identification and validation are separate.
"""
import argparse
import json
from pathlib import Path
import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel, digest
from .contact_score import body, load_episode


def fade(x):
    x = np.clip(x,0.,1.)
    return x*x*(3-2*x)


def arm_features(m, c, names, q, obj, dofs, derivatives=False):
    """Centroid of the three distal links, wrist orientation and finger spread."""
    features, jac = [], []
    ids = [[m.m.body(side+"_hand_"+digit+"_link").id
            for digit in ("thumb_2","index_1","middle_1")] for side in c["active_hands"]]
    for pose, o in zip(q,obj):
        m.pose(pose,o,names,collisions=False)
        rows, blocks = [], []
        for side, links in zip(c["active_hands"], ids):
            w, R = body(m,side+"_wrist_yaw_link")
            tips = m.d.xpos[links]@m.R.T + m.t
            point = tips.mean(axis=0)
            rows.append(np.r_[point,R.ravel(),tips.ravel(),w])
            if derivatives:
                P,A = np.zeros((2,3,m.m.nv))
                mj.mj_jac(m.m,m.d,P,A,m.d.xpos[links].mean(axis=0),m.m.body(side+"_wrist_yaw_link").id)
                blocks.extend([m.R@P[:,dofs], m.R@A[:,dofs]])
        features.append(rows)
        if derivatives:
            jac.append(np.vstack(blocks))
    return np.array(features), np.array(jac)


def discrepancy(got, want):
    def rot(x):
        return x[:,:,3:12].reshape(-1,3,3)
    err = Rotation.from_matrix(rot(got) @ rot(want).transpose(0,2,1)).as_rotvec()
    d = np.concatenate([got[:,:,:3]-want[:,:,:3],err.reshape(*got.shape[:2],3)],axis=2)
    dist = np.linalg.norm(got[:,:,12:21].reshape(*got.shape[:2],3,3)
                          - want[:,:,12:21].reshape(*got.shape[:2],3,3), axis=-1)
    return d.reshape(len(d),-1),dist


def load(root):
    score = root/"audit"/"scores.json"
    audit = json.loads(score.read_text())
    results = root/"results"
    path = results/"report.json"
    assert digest(path)==audit["report_sha256"] and audit["complete"]
    doc = json.loads(path.read_text())
    assert doc["complete"] and doc["protocol"]=="six_contact_trials_v1"
    ref = Path(doc["reference_dir"])
    assert digest(ref/"manifest.json")==doc["manifest_sha256"]
    bank = doc["study"]["command_bank"]
    bpath = Path(bank["path"])
    assert digest(bpath)==bank["sha256"]
    prior = json.loads(bpath.read_text())
    assert prior["complete"] and prior["manifest_sha256"]==doc["manifest_sha256"]
    return results, audit, doc, ref, prior, bpath


def observations(context, c, m, names, clock, cols, dofs, want, onset, carry):
    results, audit, doc, ref, prior, path = context
    spec, = [v for v in prior["clips"] if v["clip"]==c["clip"]]
    source = path.parent/spec["file"]
    assert digest(source)==spec["sha256"]
    with np.load(source) as bank:
        np.testing.assert_array_equal(names[:29],bank["names"])
        commands = bank["delta"]
    data = {}
    for case in audit["rows"]:
        if case["clip"]!=c["clip"]: continue
        variant = case["variant"]
        slot = case["slot"]
        assert variant==spec["variants"][slot]
        z = load_episode(results,case)
        times = z["time"]
        ix = np.searchsorted(times,clock-.00001).clip(0,len(times)-1)
        order = [z["joint_names"].tolist().index(n)+7 for n in names]
        q = np.c_[z["qpos"][ix,:7],z["qpos"][ix][:,order]]
        obj = z["object_pose_wxyz"][ix]
        actual,_ = arm_features(m,c,names,q,obj,dofs)
        error, dist = discrepancy(actual,want)
        ok = (clock<=times[-1]) & (clock>=onset-.4) & (clock<=carry+.1)
        # Truncation is explicitly penalized. An unobserved early termination
        # cannot win by omitting high error frames.
        if times[-1]<onset+.1:
            continue
        end = min(np.searchsorted(clock,times[-1]-.01),len(clock)-1)
        error[end+1:]=error[end]
        force = np.linalg.norm(z["object_hand_force"],axis=-1)
        hit = np.ones(len(times),bool)
        mask = (times>onset-.18)&(times<carry+.24)
        for side in c["active_hands"]:
            digit = [k for k,s in enumerate(doc["contact_filter_bodies"]) if s.startswith(side+"_")]
            hit &= force[:,digit].sum(1)>.1
        rot = np.linalg.norm(error.reshape(len(clock),-1,6)[ok,:,3:],axis=-1)
        # Selection by pre-load tracking first, then evidence of actual
        # loaded transport. Discourage early strikes, not incidental taps.
        early = times<onset-.18
        shift = np.linalg.norm(z["object_pose_wxyz"][:,:3]-z["object_pose_wxyz"][0,:3],axis=1)
        off = float(shift[early].max(initial=0))
        hand = float((hit&mask).sum()*.005)
        metrics = dict(tip_mm=float(1000*dist[ok].mean()),angle_rad=float(rot.mean()),
                       early_shift_mm=1000*off,contact_s=hand,
                       early_contact_s=float((hit&early).sum()*.005),travel_s=case["longest_joint_s"],
                       carry_joint=case["carry_joint"],ended=case["complete_episode"],
                       native=case["native_pass"],task=case["task_pass"],all_pass=case["all_pass"])
        rank = (metrics["tip_mm"] + 50*metrics["angle_rad"] + .35*min(150.,metrics["early_shift_mm"])
                + 55*(not metrics["ended"]) + 8*(not metrics["native"]) - 22*min(.6,hand)
                - 180*min(.5,case["longest_joint_s"]) - 300*metrics["carry_joint"]
                - 1000*metrics["task"] - 2000*metrics["all_pass"])
        row = data.setdefault(variant,dict(command=commands[slot][:,cols-7],errors=[],measurements=[],ranking=[]))
        np.testing.assert_allclose(row["command"],commands[slot][:,cols-7],atol=1.e-6)
        row["errors"].append(error)
        row["measurements"].append(metrics)
        row["ranking"].append(rank)
    output = []
    for variant, group in data.items():
        output.append(dict(variant=variant,job=results.parent.name,command=group["command"],
                           error=np.median(group["errors"],axis=0),measurements=group["measurements"],
                           ranking=float(np.mean(group["ranking"])+.15*np.std(group["ranking"]))))
    return output

def refine(contexts,c,info,rng,records):
    refs = contexts[0][3]
    m = RegisteredModel(refs,c)
    t,q,obj,names = m.load()
    from .grip_clock import measured_grip
    proof = measured_grip(records,contexts[0][2]["manifest_sha256"],c,t,obj)
    onset = t[proof["closure_frame"]]
    carry = t[proof["first_lift_frame"]]
    info["measured_grip"] = proof
    edit = (t>=max(1.0,onset-1.65))&(t<min(t[-1]-.01,carry+1.4))
    clock = t[edit]
    use = lambda n: any(n.startswith(s+"_") for s in c["active_hands"]) and any(
                                 k in n for k in ["shoulder","wrist","elbow"])
    cols = np.array([i+7 for i,n in enumerate(names[:29]) if use(n)])
    nj = len(cols)
    assert nj==len(c["active_hands"])*7
    jids = [m.m.joint(names[k-7]).id for k in cols]
    dofs = m.m.jnt_dofadr[jids]
    limits = m.m.jnt_range[jids]
    base = q[:,cols]
    low,high = np.maximum(-.394,limits[:,0]-base),np.minimum(.394,limits[:,1]-base)
    target,A = arm_features(m,c,names,q[edit],obj[edit],dofs,True)
    pool = [s for ctx in contexts for s in observations(ctx,c,m,names,clock,cols,dofs,target,onset,carry)]
    pool.sort(key=lambda s:s["ranking"])
    assert any(s["variant"]=="control" for s in pool)
    # Same controller, no sharing of joint coordinates between embodiments.
    # Near-duplicate rows provide a repeat measurement rather than a new direction.
    best = pool[0]
    evidence = [{k:v for k,v in s.items() if k not in ("command","error")} for s in pool]
    info.update(fitted=evidence, first_lift_s=float(carry),closure_s=float(onset),
                selected_source=dict(job=best["job"],variant=best["variant"]))
    u = best["command"]
    filt = lambda x: gaussian_filter1d(x,2.5,axis=0,mode="nearest")
    X = np.stack([filt(s["command"][edit]) for s in pool],axis=1)
    E = np.stack([filt(s["error"]) for s in pool],axis=1)
    weights = np.array([np.exp(-min(4.0,max(0.,s["ranking"]-best["ranking"])/90.)) for s in pool])
    weights /= weights.sum()
    def centered(x):
        return x - np.sum(x*weights[None,:,None],axis=1,keepdims=True)
    # Ridge-fit the realized local derivative around an articulated FK prior.
    # Use observed motion rather than target proximity to infer the response.
    x = centered(X)
    y = centered(E)
    prior = .70*A
    xt = x.transpose(0,2,1) * (weights*len(pool))[None,None,:]
    update = np.linalg.solve(xt@x+np.eye(nj)*.19**2,xt @ (y-x@prior.transpose(0,2,1)))
    identified = filt(prior+update.transpose(0,2,1))
    err = filt(best["error"])
    # Avoid trying to follow a tipped object or a failed late posture.
    stable = np.where(clock<=carry+.12)[0][-1]
    err[stable+1:] = np.median(err[stable-4:stable+1],axis=0)
    control = np.zeros((len(t),nj))
    cap = fade((clock-max(1.,onset-1.65))/.95)*fade((carry+1.4-clock)/.92)
    def limited(change):
        step = np.array(change).copy()
        step = filt(step / np.maximum(1.,np.max(np.abs(step),axis=-1,keepdims=True)/.275))
        out = u.copy()
        out[edit] += step*cap[:,None]
        out = np.clip(out,low,high)
        # The arm update is smooth across activation, release and soft saturation.
        out = np.clip(gaussian_filter1d(out,1.4,axis=0,mode="nearest"),low,high)
        out[t<=1.] = 0.
        return out
    def inverse(J,goal,w=.10,reg=.094):
        v = np.tile([1,1,1,w,w,w],len(c["active_hands"]))
        B = J*v[None,:,None]
        JT = B.transpose(0,2,1)
        return np.linalg.solve(JT@B+np.eye(nj)*reg**2,JT@(goal*v)[:,:,None])[:,:,0]
    # Multiple gains enable a conservative update if the controller is discontinuous.
    pred = inverse(identified,-err)
    raw = inverse(A,-err)
    fixed = np.broadcast_to(np.median(pred[(clock>onset-.2)&(clock<onset+.10)],axis=0),pred.shape)
    methods = dict(control=control,incumbent=u,feedback=limited(.8*pred),
        feedback_half=limited(.4*pred), feedback_fk=limited(.9*raw),
        steady=limited(.9*fixed), centroid=limited(inverse(identified,-err,.034)),
        orientation=limited(inverse(identified,-err,.205)))
    # Symmetric probes give independent directions for the next identification.
    # Tilt and translation are sampled in the calibrated global frame.
    axes = np.eye(6)
    if len(c["active_hands"])==2:
        mirror = np.diag([1,-1,1,-1,1,-1])
        axes = np.hstack((axes,axes@mirror))
    for i,axis in enumerate(axes[:3]):
        delta = inverse(A,np.broadcast_to(.044*axis,err.shape))
        for sign,name in [(-1,"minus"),(1,"plus")]:
            methods["probe_"+"xyz"[i]+"_"+name] = limited(.65*pred+sign*delta)
    for k in range(2):
        a = rng.normal(size=nj)
        methods["probe_joint_"+str(k)] = limited(.62*pred+.15*a/abs(a).max())
    assert len(methods)==16
    labels = list(methods)
    full = np.zeros((len(labels),len(t),29))
    for k,u2 in enumerate(methods.values()):
        full[k][:,cols-7] = u2
        assert np.max(abs(u2))<=.4 and (u2>=low-1.e-5).all() and (u2<=high+1.e-5).all()
    info.update(command_max_rad={name:float(np.max(abs(x))) for name,x in methods.items()},
                delta_speed_rad_s={name:float(np.max(abs(np.diff(x,axis=0)))*30) for name,x in methods.items()})
    return full,labels,names[:29]


def build(roots,output,seed,records):
    contexts = [load(p) for p in roots]
    base = contexts[0][2]
    assert all(x[2]["manifest_sha256"]==base["manifest_sha256"] and
               x[2]["checkpoints"]==base["checkpoints"] and
               x[2]["sonic_sha256"]==base["sonic_sha256"] for x in contexts)
    checkpoint, = base["checkpoints"].keys()
    rng = np.random.default_rng(seed)
    output.mkdir(parents=True,exist_ok=False)
    doc = dict(complete=False,manifest_sha256=base["manifest_sha256"],seed=seed,clips=[],
         method=__doc__,history=[dict(job=str(p),scores_sha256=digest(p/"audit"/"scores.json")) for p in roots])
    clips = json.loads((contexts[0][3]/"manifest.json").read_text())["clips"]
    for c in clips:
        info = dict(clip=c["clip"])
        full,labels,names = refine(contexts,c,info,rng,records)
        perm = rng.permutation(len(labels))
        order = np.r_[perm,perm[::-1]]
        path = output/(c["clip"]+".npz")
        np.savez(path,names=np.array(names),delta=full[order])
        info.update(file=path.name,sha256=digest(path),variants=[labels[k] for k in order])
        doc["clips"].append(info)
        print(c["clip"],info["selected_source"],info["fitted"][0]["measurements"][0],flush=True)
    doc["complete"] = True
    path = output/"bank.json"
    path.write_text(json.dumps(doc,indent=2,allow_nan=False))
    spec = dict(checkpoints=[checkpoint],copies=len(order),command_bank=dict(path=str(path),sha256=digest(path)))
    (output/"study.json").write_text(json.dumps(spec))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs",type=Path,nargs="+")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--contacts",type=Path,required=True)
    a=p.parse_args()
    build(a.jobs,a.output,a.seed,a.contacts)
