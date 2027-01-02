"""Construct a paired test of feedback applied to encoder inputs only.

ATLAS-inspired bounded reach correction under the frozen tracker. This is a
classical servo tested against identified commands, not the learned actor or
the world-model ensemble from ATLAS. The target grasp comes from a separate
verified physical replay, placed on the original object trajectory. Neither
the live object's pose nor contact forces are required by the online rule.
"""
from pathlib import Path
import argparse
import json

import mujoco as mj
import numpy as np

from .carry_refinement import dataset, rank, wrist_targets, smooth, fade
from .contact_score import body
from .grip_clock import measured_grip
from .reference_diagnostics import RegisteredModel, digest


# Position and rotation increments, leak, shoulder-relative fraction,
# transport-only, Cartesian limit, prior command fraction.
GAINS = {
    "control": (0.,0.,0.,0.,0.,0.,0.),
    "incumbent": (0.,0.,0.,0.,0.,0.,1.),
    "soft": (.042,.018,.028,0.,0.,.095,1.),
    "world": (.080,.043,.022,0.,0.,.135,1.),
    "quick": (.132,.070,.027,0.,0.,.15,1.),
    "position": (.088,0.,.018,0.,0.,.135,1.),
    "orientation": (.063,.107,.022,0.,0.,.13,1.),
    "shoulder": (.082,.045,.024,.42,0.,.135,1.),
    "shoulder_local": (.075,.038,.026,.85,0.,.135,1.),
    "carry_soft": (.043,.019,.03,0.,1.,.12,1.),
    "carry_world": (.085,.043,.019,0.,1.,.14,1.),
    "carry_position": (.095,0.,.025,0.,1.,.14,1.),
    "carry_orientation": (.074,.099,.024,0.,1.,.145,1.),
    "online_only": (.082,.045,.016,0.,0.,.145,0.),
    "blended": (.088,.054,.015,0.,0.,.145,.55),
    "damped": (.076,.044,.068,0.,0.,.10,1.),
}


def plan(refs, clip, records, manifest):
    m = RegisteredModel(refs,clip)
    t,q,obj,names = m.load()
    timing = measured_grip(records,manifest,clip,t,obj)
    start, lift = t[timing["closure_frame"]], t[timing["first_lift_frame"]]
    sides = ("left","right")
    with np.load(records/(clip["clip"]+".npz")) as z:
        end = t[np.flatnonzero(z["carry"])[-1]]
        x,R = wrist_targets(z,obj,sides)
        p = z["contact_position"]
        used = z["contact_mask"] & z["carry"][:,None]
        contacts = []
        for h,side in enumerate(sides):
            cols = [i for i,k in enumerate(z["body_names"]) if k.startswith(side+"_")]
            b,k = np.nonzero(used[:,cols])
            if side not in clip["active_hands"]:
                contacts.append(np.zeros(3))
                continue
            assert len(b)
            active_pts = p[b,np.array(cols)[k]]
            relative = (z["wrist_axes"][b,h].transpose(0,2,1) @
                        (active_pts-z["wrist_xyz"][b,h])[:,:,None])[...,0]
            contacts.append(np.median(relative,axis=0))
    contacts = np.array(contacts).clip(-.18,.18)
    X = x + (R @ contacts[None,:,:,None])[...,0]
    shoulder = np.empty_like(x)
    cols = np.array([[k for k,n in enumerate(names[:29]) if n.startswith(s+"_")
                    and any(w in n for w in ("elbow","wrist","shoulder"))] for s in sides])
    assert cols.shape==(2,7)
    ids = np.array([[m.m.joint(names[j]).id for j in arm] for arm in cols])
    dofs = m.m.jnt_dofadr[ids]
    lo,hi = np.moveaxis(m.m.jnt_range[ids],-1,0)
    B = np.empty((len(t),2,6,7))
    for i,pose in enumerate(q):
        m.pose(pose,obj[i],names,collisions=False)
        for h,s in enumerate(sides):
            shoulder[i,h],_ = body(m,s+"_shoulder_pitch_link")
            wrist = m.m.body(s+"_wrist_yaw_link").id
            a,r = np.zeros((2,3,m.m.nv))
            anchor = m.d.xpos[wrist]+m.d.xmat[wrist].reshape(3,3)@contacts[h]
            mj.mj_jac(m.m,m.d,a,r,anchor,wrist)
            B[i,h] = np.vstack([m.R@a[:,dofs[h]],m.R@r[:,dofs[h]]])
    scale = np.array([1.,1.,1.,.126,.126,.126])
    J = B*scale[None,None,:,None]
    JT = J.transpose(0,1,3,2)
    K = np.linalg.solve(JT@J+np.eye(7)*.095**2, JT)*scale[None,None,None,:]
    release = fade((end+.65-t)/.55) if end<t[-1]-.35 else np.ones(len(t))
    enter = fade((t-max(1.0,start-1.62))/.72)
    travel = fade((t-max(start+.01,lift-.1))/.42)
    return dict(columns=cols, contact_anchor=contacts, active_hand=np.array([s in clip["active_hands"] for s in sides]),
              lower=lo,upper=hi,inv=smooth(K,1.5),wrist_rotation=R,center=X,shoulder=shoulder,
              ramp=np.stack((enter*release,travel*release),axis=1)), names, timing


def run(records,history,output,seed):
    sources = [dataset(job,json.loads(evt.read_text())) for job,evt in history]
    doc,refs,_ = sources[0]
    assert all(r==refs and all(d[k]==doc[k] for k in ("manifest_sha256","checkpoints","sonic_sha256"))
               for d,r,_ in sources)
    result = dict(complete=False,method=__doc__,seed=seed,clips=[],manifest_sha256=doc["manifest_sha256"],
                  online="bounded_contact_servo_v1",gains=GAINS,
                  history=[dict(job=str(p),scores=digest(p/"audit/scores.json"),events=digest(e)) for p,e in history])
    output.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(seed)
    for c in json.loads((refs/"manifest.json").read_text())["clips"]:
        clip=c["clip"]
        best=min([item for _,_,motions in sources for item in motions[clip].values()],key=rank)
        params,names,timing=plan(refs,c,records,doc["manifest_sha256"])
        assert names==best["names"]
        perm = rng.permutation(len(GAINS))
        order = [list(GAINS)[i] for i in np.r_[perm,perm[::-1]]]
        target=output/(clip+".npz")
        a=best["arms"]
        b=best["hands"]
        np.savez(target,names=np.array(names[:29]),finger_names=np.array(names[29:]),
                 delta=np.stack([a*GAINS[k][-1] for k in order]),
                 motor=np.stack([b*(k!="control") for k in order]),**params)
        result["clips"].append(dict(clip=clip,source=best["root"],source_variant=best["variant"],
            file=target.name,sha256=digest(target),variants=order,timing=timing,
            anchor_m=params["contact_anchor"].tolist()))
        print(clip,best["root"],best["variant"],np.round(params["contact_anchor"],3).tolist(),flush=True)
    result["complete"]=True
    file=output/"bank.json"
    file.write_text(json.dumps(result,indent=2,allow_nan=False))
    (output/"study.json").write_text(json.dumps(dict(copies=len(order),checkpoints=["4999"],
                      command_bank=dict(path=str(file),sha256=digest(file)))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("records",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--history",nargs=2,type=Path,action="append",required=True)
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    run(a.records,a.history,a.output,a.seed)
