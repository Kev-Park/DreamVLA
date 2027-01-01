"""Update a prior contact proposal without discarding a working prefix.

Fit a few temporally supported corrections in joint space from dense measured
link contacts. Adjacent contacts with compatible gradients share a correction.
During a carried-object near-collision with the torso, move both tool frames
together along the separation normal. No object, stance or clock edits.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.stats import qmc

from .prepare_load_relief import measured_events, bound_delta
from .prepare_load_transfer import pulse, export, retime
from .reference_diagnostics import RegisteredModel, digest
from .refit_contact_transition import arm


def load(path):
    return json.loads(Path(path).expanduser().read_text())


def escape(model, trace, t, q, obj, names):
    # Use measured poses, with no assumption about which leg or side is near.
    lo = model.clip["contact_interval"][0]/30
    hi = model.clip["contact_release_evidence"]["finger_opening_interval_frames"][0]/30
    T = trace["time"]
    best = None
    for j in np.where((T>lo)&(T<hi))[0][::3]:
        model.pose(trace["qpos"][j],trace["object_pose_wxyz"][j],names)
        for hit in model.d.contact:
            a,b = int(hit.geom1),int(hit.geom2)
            if hit.dist >= -.0001 or "object" not in (model.kinds[a],model.kinds[b]):
                continue
            h = b if model.kinds[a]=="object" else a
            if model.kinds[h]!="robot" or not model.enabled(h):
                continue
            link = model.m.body(model.m.geom_bodyid[h]).name
            if any(part in link for part in ["hand","wrist","finger"]):
                continue
            if best is None or -hit.dist>best["depth_m"]:
                normal = model.R @ hit.frame[:3] * (-1 if h==b else 1)
                best=dict(depth_m=float(-hit.dist),link=link,time_s=float(T[j]),direction=normal.tolist())
    if not best:
        return np.zeros_like(q[:,7:36]),None
    mid=best["time_s"]
    duration=min(.9,(mid-lo)*.6,(hi-mid)*.6)
    assert duration>.03
    w=pulse(t,mid-duration,mid-duration*.34,mid+duration*.34,mid+duration)
    result=np.zeros_like(q[:,7:36])
    cols=np.array([i for i,n in enumerate(names[:29]) if arm(n)])
    dofs=np.array([model.m.jnt_dofadr[model.m.joint(names[i]).id] for i in cols])
    ids=[model.m.body(h+"_wrist_yaw_link").id for h in model.clip["active_hands"]]
    for k in np.flatnonzero(w>0):
        model.pose(q[k],obj[k],names,collisions=False)
        J=np.zeros((2,len(ids),3,model.m.nv))
        for m,b in enumerate(ids):
            mj.mj_jacBody(model.m,model.d,J[0,m],J[1,m],b)
        jac=model.R@J[:,:,:,dofs];jac[1]*=.22
        jac=jac.reshape(-1,len(cols))
        target=np.zeros((2,len(ids),3))
        target[0]=np.array(best["direction"])*w[k]*(best["depth_m"]+.003)
        result[k,cols]=np.linalg.lstsq(np.vstack([jac,.025*np.eye(len(cols))]),
                       np.r_[target.ravel(),np.zeros(len(cols))],rcond=None)[0]
    return result,best


def components(t, names, events, proximal, duration):
    pieces=[]
    for ev in events:
        tm=ev["time_s"]
        g=np.asarray(ev["jacobian_m_per_rad"])
        wh=np.array([1. if "wrist" in name else proximal for name in names[:29]])
        d=g*wh
        grad=d/(g@d+.018**2)
        change=np.clip(grad*(ev["sdk_depth_m"]-.002),-.032,.032)
        match=None
        for piece in pieces:
            u=piece["direction"]
            if ev["link"]==piece["link"] and g@u>.85*np.linalg.norm(g)*np.linalg.norm(u):
                match=piece
                break
        if match is None:
            match=dict(link=ev["link"],direction=g,values=[],tm=[])
            pieces.append(match)
        match["tm"].append(tm)
        match["values"].append(change)
    basis=[]
    for piece in pieces:
        start,end=min(piece["tm"]),max(piece["tm"])
        w=pulse(t,start-duration,start-.03,end+.045,end+duration)[:,None]
        basis.append(w*np.mean(piece["values"],axis=0))
    return np.stack(basis)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ["probe","cooked","output"]:
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--case-data",required=True)
    args=p.parse_args()
    d=load(args.probe/"report.json")
    assert d["complete"] and d["articulation_kinematics_flushed_before_step"]
    case,=[x for x in d["cases"] if x["data"]==args.case_data]
    clip=case["clip"]
    slot=case["env_id"]//6
    assert case["data"]==f"{clip}_profile{slot}_iteration0.npz"
    asset=Path(d["assets_path"])
    assert digest(asset)==d["assets_sha256"]
    b=load(asset);refs=Path(b["reference_dir"])
    assert digest(refs/"manifest.json")==d["reference_manifest_sha256"]
    mf=load(refs/"manifest.json");c=mf["clips"][case["env_id"]%6]
    assert c["clip"]==clip and digest(args.probe/case["data"])==case["data_sha256"]
    with np.load(args.probe/case["data"]) as z:trace=dict(z)
    settings=b["pickup_probe"]
    assert len(settings["profiles"])==32
    asset_model=RegisteredModel(refs,c)
    t,Q,O,names=asset_model.load()
    source=Q[:,7:36].copy()
    bank=next((x for x in settings.get("arm_reference_banks",[]) if x["clip"]==clip),None)
    if bank:
        assert bank in d["unmaterialized_arm_reference_variants"]
        assert digest(bank["path"])==bank["sha256"] and bank["reference_sha256"]==c["reference_sha256"]
        with np.load(bank["path"]) as z:Q[:,7:36]=z["body"][slot]
    finger=settings["profiles"][slot].get("finger_reference_variants",{}).get(clip)
    file=refs/c["reference"]
    if finger:
        assert digest(finger["path"])==finger["sha256"]
        file=finger["path"]
    with np.load(file) as z:motor=z["finger_joint_positions"].copy()
    clear,hit=escape(asset_model,trace,t,Q,O,names)
    spec=dict(path=str(args.cooked.resolve()),sha256=digest(args.cooked))
    model=RegisteredModel(refs,dict(c,native_cooked_hand_collision=spec))
    ev=measured_events(model,trace,d["robot_contact_filter_bodies"])
    ev=[x for x in ev if x["sdk_depth_m"]>.00297]
    assert ev
    s=c["contact_release_evidence"]["finger_opening_interval_frames"][0]/30
    limits=np.array([model.m.joint(n).range for n in names[:29]])
    args.output.mkdir(parents=True,exist_ok=False)
    r=dict(complete=False,source_probe=str(args.probe.resolve()),source_sha256=digest(args.probe/"report.json"),
           case=case["data"],cooked=spec,events=ev,carry_escape=hit,method=__doc__,batches=[])
    q=Q[:,7:36]
    for group in range(2):
        recipe=[];paths=[];fingers=[]
        short=components(t,names,ev,[0.,.025][group],.17)
        long=components(t,names,ev,[0.,.025][group],.52)
        count=len(short)
        for k,x in enumerate(qmc.Sobol(count+3,scramble=True,seed=2007+group).random_base2(5)):
            ii=x[:count]*1.95-.1
            w=x[count]
            hip=1.+.68*x[count+1]
            correction=np.tensordot(ii,(1-w)*short+w*long,axes=1)
            advance=0. if group==0 else (x[-1]-.5)*.07
            if k==slot and group==0:
                ii[:]=0.;hip=0.;correction.fill(0.)
            change=bound_delta(source,q-source+hip*clear+correction,*limits.T)
            path=source+change
            assert abs(change).max()<.40 and abs(np.diff(path,axis=0)).max()<.2401
            paths.append(path)
            fingers.append(retime(t,motor,s,advance) if finger or advance else None)
            recipe.append(dict(pressure_scale=ii.tolist(),temporal_mix=w,hip=hip,advance=advance))
        r["batches"].append(export(args.output/f"group{group}",b,mf,c,t,names,np.array(paths),fingers,recipe))
    r["complete"]=True
    (args.output/"report.json").write_text(json.dumps(r,indent=2))
    print("CONTACT_UPDATE",len(ev),count,hit,flush=True)


if __name__=="__main__":
    main()
