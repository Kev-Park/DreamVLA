"""Bounded iterative correction of a free tracker's reach and carry commands.

A command is tested *against* an immutable demonstration. Measured pickup,
pose errors and loss of support are compared over matched scenes. Repetitions
with the same command are grouped before selection. The contact record comes
from a separate physically verified execution. No online access to object
state, change to the tracker, target, controller or reset is required.
"""
from pathlib import Path
import argparse
import json

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .contact_score import load_episode
from .finger_command_study import fingers
from .grip_clock import measured_grip
from .paired_refinement import fade, load
from .reference_diagnostics import RegisteredModel, digest


def smooth(x, width=2.7):
    return gaussian_filter1d(x, width, axis=0, mode="nearest")


def clamp_vec(x, radius):
    return x / np.maximum(1., np.linalg.norm(x, axis=-1, keepdims=True) / radius)


def dataset(root, events):
    raw, audit, doc, refs, bank, file = load(root)
    assert events["jobs"][root.name] == digest(raw/"report.json")
    assert list(doc["checkpoints"]) == ["4999"]
    rows = {x["case_sha256"]: x for x in events["trials"] if x["job"] == root.name}
    clips = {}
    for item in bank["clips"]:
        src = file.parent/item["file"]
        assert digest(src) == item["sha256"]
        with np.load(src, allow_pickle=False) as z:
            arms, hands = z["delta"], z["motor"]
            names = list(z["names"]) + list(z["finger_names"])
        methods = {}
        for case in audit["rows"]:
            if case["clip"] != item["clip"]:
                continue
            i = case["slot"]
            key = item["variants"][i]
            assert case["variant"] == key
            block = methods.setdefault(key, dict(root=root.name, variant=key, path=raw,
                                           arms=arms[i], hands=hands[i], names=names, cases=[]))
            assert np.array_equal(block["arms"], arms[i]) and np.array_equal(block["hands"], hands[i])
            block["cases"].append((case, rows[case["data_sha256"]]))
        clips[item["clip"]] = methods
    return doc, refs, clips


def rank(block):
    """Select a correction source by repeated results, never by a best slot."""
    ranks = []
    for r, e in block["cases"]:
        bad = r["preclose"]
        err = np.mean([v["wrist_error_mm"] + .95*v["orientation_deg"]
                       for v in bad.values()]) if bad else 500.
        early = min(160., e["maximum_early_shift_mm"] + e["maximum_early_tilt_deg"])
        end = min(1., r["end_error_m"]/.25)
        missing = len(r["required_hands"]) - len(bad)
        # The supplementary lift requires both hands on a bimanual payload.
        progress = min(1., e["longest_event_s"]/(r["carry_samples"]*.005))
        ranks.append(float(.80*err + .70*early + 130*missing + 45*end
            + 96*(not r["complete_episode"]) + 55*(not r["native_pass"])
            - 36*r["grasp_window_contact"] - 50*r["carry_contact"]
            - 195*progress - 245*r["carry_joint"] - 40*e["mean_patch_recall"]
            - 240*r["task_pass"] - 500*r["all_pass"]))
    return float(np.mean(ranks) + .25*np.std(ranks))


def wrist_targets(z, obj, sides):
    """Pose the verified local grasp in the measured video object's goal frame."""
    R = Rotation.from_quat(obj[:, [4,5,6,3]]).as_matrix()
    ids = [int(s=="right") for s in sides]
    rot = R[:,None] @ z["wrist_axes"][:,ids]
    x = obj[:,None,:3] + (R[:,None] @ z["wrist_xyz"][:,ids,:,None])[...,0]
    return x, rot


def observe(m, c, block, names, t, target, obj, onset, lift, dofs):
    """Get measured response at the hand, including the changed torso pose."""
    sides = c["active_hands"]
    x, R = target
    joints = [m.m.body(s+"_wrist_yaw_link").id for s in sides]
    obs = []
    for row, event in block["cases"]:
        z = load_episode(block["path"], row)
        if z["time"][-1] < onset+.05:
            continue
        order = [z["joint_names"].tolist().index(n)+7 for n in names]
        ix = np.searchsorted(z["time"], t-.00001).clip(0, len(z["time"])-1)
        q = np.c_[z["qpos"][ix,:7], z["qpos"][ix][:,order]]
        o = z["object_pose_wxyz"][ix]
        position, angles, jac = [], [], []
        for p, op in zip(q, o):
            m.pose(p, op, names, collisions=False)
            points, frames, deriv = [], [], []
            for body_id in joints:
                points.append(m.R @ m.d.xpos[body_id] + m.t)
                frames.append(m.R @ m.d.xmat[body_id].reshape(3,3))
                lin, ang = np.zeros((2,3,m.m.nv))
                mj.mj_jacBody(m.m, m.d, lin, ang, body_id)
                deriv.append(np.vstack([m.R @ lin[:,dofs], m.R @ ang[:,dofs]]))
            position.append(points)
            angles.append(frames)
            jac.append(deriv)
        rot = R @ np.swapaxes(np.array(angles), -1,-2)
        angle = Rotation.from_matrix(rot.reshape(-1,3,3)).as_rotvec().reshape(x.shape)
        # Only allocate transport error to arms which have acquired the object.
        # Ignoring a dropped prop here prevents a false "reach the floor" command.
        w = np.linalg.norm(z["object_hand_force"][ix],axis=2)
        hits = np.stack([w[:,7*int(s=="right"):7+7*int(s=="right")].sum(1)>.1 for s in sides],axis=1)
        loaded = smooth(hits.all(1).astype(float), 3.) * fade((t-lift+.13)/.25)
        loaded *= fade((.32 - np.linalg.norm(o[:,:3]-obj[:,:3],axis=1))/.1)
        mask = fade((z["time"][-1]+.12-t)/.15) if not row["complete_episode"] else np.ones(len(t))
        delta = x-np.array(position)
        assert z["actions"].shape[1]==70
        clocks = np.arange(len(z["actions"]))*.02
        acts = np.stack([np.interp(t,clocks,ch) for ch in (.25*np.tanh(z["actions"][:,-6:])).T],1)
        obs.append(dict(pos=delta*mask[:,None,None], angle=angle*mask[:,None,None],
                obj=(obj[:,:3]-o[:,:3])*mask[:,None], loaded=loaded*mask,
                jac=np.array(jac), drive=acts, weight=mask))
    assert obs, (c["clip"],block["variant"])
    return {k:smooth(np.median([item[k] for item in obs],axis=0)) for k in obs[0]}


def inverse(J, dx, dr, weight=.13):
    v = np.array([1.,1.,1.,weight,weight,weight])
    B = (J*v[None,None,:,None]).reshape(len(J),-1,J.shape[-1])
    target = (np.concatenate((dx,dr),axis=2)*v).reshape(len(B), -1, 1)
    JT = B.transpose(0,2,1)
    return np.linalg.solve(JT@B + np.eye(B.shape[-1])*.079**2, JT@target)[:,:,0]

def plan(refs, c, info, pool, records, manifest, limits, rng):
    sides = c["active_hands"]
    m = RegisteredModel(refs,c)
    t,q,obj,names = m.load()
    timing = measured_grip(records, manifest, c, t, obj)
    start, lift = t[timing["closure_frame"]], t[timing["first_lift_frame"]]
    with np.load(records/(c["clip"]+".npz")) as z:
        goal = wrist_targets(z, obj, sides)
        finish = t[np.flatnonzero(z["carry"])[-1]]
    with np.load(refs/c["reference"]) as z:
        motor = z["finger_joint_positions"]
        assert list(z["finger_joint_names"]) == names[29:] == limits["names"]
    cols = np.array([k for k,n in enumerate(names[:29]) if any(n.startswith(s+"_") for s in sides)
                     and any(w in n for w in ("shoulder","elbow","wrist"))])
    assert len(cols) == len(sides)*7
    jids = [m.m.joint(names[j]).id for j in cols]
    dofs = m.m.jnt_dofadr[jids]
    qref = q[:,cols+7]
    lo,hi = m.m.jnt_range[jids].T
    best = min(pool, key=rank)
    assert best["names"]==names
    info.update(clip=c["clip"],timing=timing,closure_s=float(start),active_hands=sides,
                source=best["root"],source_variant=best["variant"],source_rank=rank(best),
                source_evidence=[dict(slot=r["slot"],task=r["task_pass"],contact=r["carry_contact"],
                    lift=e["longest_event_s"]) for r,e in best["cases"]])
    obs = observe(m,c,best,names,t,goal,obj,start,lift,dofs)
    arm = best["arms"]
    hand = best["hands"]
    release = np.ones_like(t) if finish>t[-1]-.4 else fade((finish+.75-t)/.65)
    on = fade((t-max(1.,start-1.65))/.85)*release
    lift_gate = fade((t-max(start+.02,lift-.22))/.46)
    approach = on*(1-lift_gate)
    lift_on = on*lift_gate
    motion = fade((t-max(1.,start-1.18))/.64)*release
    calibrated = -fingers(obs["drive"],t,sides,names[29:])*motion[:,None]
    def drive(extra=0.,shift=0.):
        cmd = np.stack([np.interp(t+shift,t,ch) for ch in motor.T],1)
        cmd = cmd + calibrated + fingers(np.full((len(t),6),extra),t,sides,names[29:])*motion[:,None]
        for j,n in enumerate(names[29:]):
            if n.split("_")[0] not in sides:
                cmd[:,j] = motor[:,j]
        cmd = np.clip(motor+np.clip(cmd-motor,-.395,.395),limits["lower"],limits["upper"])
        return np.where(motion[:,None]>0., cmd-motor, 0.)

    # Corrections use a measured Jacobian and measured contact point in the
    # *reference* object frame. Move the loaded wrist with the actual transport
    # error when all required hands are carrying, without chasing a lost prop.
    pos,ang = clamp_vec(obs["pos"],.147), clamp_vec(obs["angle"],.50)
    loaded = obs["loaded"][:,None,None]
    transport = pos*(1-.82*loaded)+.82*loaded*clamp_vec(obs["obj"],.156)[:,None,:]
    vertical = np.zeros_like(pos)
    vertical[:,:,2] = np.maximum(.018,transport[:,:,2])
    def limit(v):
        step = smooth(v/np.maximum(1., np.max(abs(v),axis=1,keepdims=True)/.28),3.)
        out = arm.copy()
        y = arm[:,cols] + step
        y = np.clip(y,np.maximum(-.394,lo-qref),np.minimum(.394,hi-qref))
        out[:,cols] = np.where((on==0)[:,None],arm[:,cols],y)
        out[t<=1.] = 0.
        return out

    def correct(reach=0.,carry=.9,direction=None,turn=.55):
        dx = pos*approach[:,None,None]*reach
        dx += (transport if direction is None else direction)*lift_on[:,None,None]*carry
        dr = ang*(approach*reach+lift_on*carry)[:,None,None]*turn
        return limit(inverse(obs["jac"],dx,dr))

    whole = correct(.74,.94)
    hold = correct(0.,1.0)
    comp = drive()
    # Both matched command removals and alternative gains are evaluated.
    methods = dict(control=(np.zeros_like(arm),np.zeros_like(hand)), incumbent=(arm,hand),
              calibrated=(arm,comp), carry=(hold,hand),
              carry_small=(correct(0.,.50),hand), carry_large=(correct(0.,1.50),hand),
              raise_only=(correct(0.,1.15,vertical,0.),hand),
              carry_regrip=(hold,comp), reach_carry=(whole,comp),
              reach_soft=(correct(.38,.83),comp),
              grip_plus=(whole,drive(.05)), grip_minus=(whole,drive(-.045)),
              rigid=(correct(1.,1.,pos,1.),comp),
              translate=(correct(.98,1.15,turn=0.),comp),
              timing=(whole,drive(0.,-.08)))
    # A new direction lets repeated searches leave a narrow correction basin.
    shift = np.broadcast_to(rng.normal(size=(1,len(sides),3)),pos.shape)
    shift = clamp_vec(shift, .041)
    methods["probe"] = limit(inverse(obs["jac"],(.5*pos+shift)*approach[:,None,None]
                                     + transport*lift_on[:,None,None],.36*ang*on[:,None,None])),comp
    assert len(methods)==16
    for k,(a,b) in methods.items():
        assert not a[t<=1.].any() and not b[t<=1.].any()
        assert np.max(abs(a))<=.4 and np.max(abs(b))<=.401
        assert np.isfinite(a).all() and np.isfinite(b).all()
        assert np.max(qref+a[:,cols]-hi)<.001 and np.max(lo-qref-a[:,cols])<.001
    info.update(peak_arm={k:float(abs(x).max()) for k,(x,_) in methods.items()},
                peak_motor={k:float(abs(x).max()) for k,(_,x) in methods.items()},
                wrist_error_mm_during_grasp=(pos[(t>=start-.1)&(t<=start+.2)].mean(0)*1000).tolist())
    return methods,names


def run(assets,records,history,output,seed):
    sources = []
    parents = []
    for job,path in history:
        evt = json.loads(path.read_text())
        assert evt["complete"]
        sources.append(dataset(job,evt))
        parents.append(dict(root=str(job),scores=digest(job/"audit/scores.json"),events=str(path),sha=digest(path)))
    doc,refs,_ = sources[0]
    assert all(r==refs and all(d[k]==doc[k] for k in ("manifest_sha256","checkpoints","sonic_sha256"))
               for d,r,_ in sources)
    bundle = json.loads(assets.read_text())
    assert Path(bundle["reference_dir"]).resolve()==refs.resolve()
    proof = bundle["full_pickup_validation"]
    path = Path(proof["path"])
    assert digest(path)==proof["sha256"]
    checks = json.loads(path.read_text())
    result = dict(complete=False,method=__doc__,seed=seed,parents=parents,clips=[],manifest_sha256=doc["manifest_sha256"])
    output.mkdir(parents=True,exist_ok=False)
    rng = np.random.default_rng(seed)
    for c in json.loads((refs/"manifest.json").read_text())["clips"]:
        clip=c["clip"]
        row,=[r for r in checks["clips"] if r["clip"]==clip]
        p=Path(row["probe_report"]["path"])
        assert digest(p)==row["probe_report"]["sha256"]
        limits = json.loads(p.read_text())["finger_target_limits_rad"]
        pool = [item for _,_,motions in sources for item in motions[clip].values()]
        info = {}
        variants,names = plan(refs,c,info,pool,records,doc["manifest_sha256"],limits,rng)
        keys = list(variants)
        perm = rng.permutation(len(keys))
        order = [keys[i] for i in np.r_[perm,perm[::-1]]]
        target = output/(clip+".npz")
        np.savez(target,names=np.array(names[:29]),finger_names=np.array(names[29:]),
                 delta=np.stack([variants[k][0] for k in order]),motor=np.stack([variants[k][1] for k in order]))
        info.update(file=target.name,sha256=digest(target),variants=order)
        result["clips"].append(info)
        print(clip,info["source"],info["source_variant"],round(info["source_rank"],2),flush=True)
    result["complete"]=True
    file=output/"bank.json"
    file.write_text(json.dumps(result,indent=2,allow_nan=False))
    (output/"study.json").write_text(json.dumps(dict(copies=len(order),checkpoints=["4999"],
                            command_bank=dict(path=str(file),sha256=digest(file)))))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","records","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--history",nargs=2,action="append",type=Path,required=True,metavar=("STUDY","EVENTS"))
    parser.add_argument("--seed",type=int,required=True)
    args=parser.parse_args()
    run(args.assets,args.records,args.history,args.output,args.seed)
