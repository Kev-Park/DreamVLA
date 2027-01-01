"""Transfer a measured grip corridor to another encounter with a similar prop.

The donor contributes a *relative* wrist pose sequence and separate physical
finger and motor curves. The recipient supplies the world route, time mapping,
root, stance and its own asset. A full lifted segment from an observed trial
can supply a hypothesis even when the release was rejected. No evidence or
clearance is inherited. Fresh native playback of the recipient is mandatory.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .assemble_reference_context import validate_six_scene_references
from .prepare_load_relief import bound_delta
from .prepare_load_transfer import Transfer, pulse
from .reference_diagnostics import RegisteredModel, digest, object_frame_bounds
from .refit_contact_transition import arm, ends
from .stance_lock import audit


def rot(pose):
    return Rotation.from_quat(pose[:,[4,5,6,3]]).as_matrix()


def interpolate(x, t, a):
    return np.stack([np.interp(x,t,v) for v in a.reshape(len(t),-1).T],1).reshape((len(x),)+a.shape[1:])


def blend_rot(a, b, amount):
    residual=Rotation.from_matrix((b@a.transpose(0,1,3,2)).reshape(-1,3,3)).as_rotvec()
    return Rotation.from_rotvec((amount[:,None,None]*residual.reshape(len(a),-1,3)).reshape(-1,3)).as_matrix().reshape(a.shape)@a


def register(t, pos, ori, obj, sample, dest, bounds, target, points, offset):
    """Transfer patch anchors with scale. Keep the wrist-to-patch lever metric."""
    width=bounds[1]-bounds[0]
    span=target[1]-target[0]
    assert (width>0.).all() and np.max(np.abs(span/width-1.))<.05
    assert points.shape==(pos.shape[1],3) and abs(points).max()<=1.1
    move=(target.mean(0)-bounds.mean(0)) + points*(span-width)*.5 + offset
    B=rot(obj)
    rel=(pos-obj[:,None,:3])@B
    rel_rot=B.transpose(0,2,1)[:,None]@ori
    F=rot(dest)
    xyz=dest[:,None,:3]+(interpolate(sample,t,rel)+move)@F.transpose(0,2,1)
    bases=np.stack([Slerp(t,Rotation.from_matrix(x))(sample).as_matrix()
                    for x in np.moveaxis(rel_rot,1,0)],1)
    return xyz,F[:,None]@bases,move


def get(assets, name):
    b=json.loads(assets.read_text())
    mf=validate_six_scene_references(b)
    c,=[c for c in mf["clips"] if c["clip"]==name]
    root=Path(b["reference_dir"])
    model=RegisteredModel(root,c)
    t,q,obj,names=model.load()
    model.pose(q[0],obj[0],names)
    bounds=object_frame_bounds(model,obj[0])
    with np.load(root/c["reference"]) as z:
        arrays=dict(z)
    return b,mf,c,model,t,q,obj,names,bounds,arrays


def command_clock(t, source_t, sync):
    pairs=np.asarray(sync,float)
    assert pairs.ndim==2 and pairs.shape[1]==2 and (np.diff(pairs,axis=0)>0.).all()
    assert abs(pairs[0]).max()<1.e-5
    assert abs(pairs[-1]-[t[-1],source_t[-1]]).max()<1.e-4
    sample=np.interp(t,pairs[:,0],pairs[:,1])
    return np.clip(sample,source_t[0],source_t[-1])


def rest_correction(t, pose, interval, limit=.006):
    """Counter small translational tracking drift while a prop rests.

    Only the wrist guide is corrected. Keep the measured motion intact for
    task scoring. Use a zero-load, visibly stationary interval in each scene.
    Freeze the last bias at the beginning of load transfer, then fade it out.
    """
    begin,full,leave,end=interval
    if not (t[0]<=begin<full<leave<end<=t[-1]):
        raise ValueError("Rest and transfer times must lie within the motion")
    delta=pose[0,:3]-interpolate(np.minimum(t,leave),t,pose[:,:3])
    R=rot(pose)
    angle=Rotation.from_matrix(R[t<=leave]@R[0].T).magnitude()
    if np.linalg.norm(delta,axis=1).max()>limit or angle.max()>.012:
        raise ValueError("Motion exceeds static registration tolerance")
    return pulse(t,*interval)[:,None]*delta


def fit(model,t,q,obj,names,desired,source_arm,spec):
    active=model.clip["active_hands"]
    start,full,leave,stop=spec["apply_s"]
    blend=pulse(t,start,full,leave,stop)
    prior=ends(model,q,obj,names,active)
    xyz=prior[0]+blend[:,None,None]*(desired[0]-prior[0])
    ori=blend_rot(prior[1],desired[1],blend)
    # The donor arm is only a branch seed. Refit to the target world with
    # the same bounded endpoint solver used for local contact corrections.
    sel=np.array([j for j,n in enumerate(names[:29]) if arm(n)])
    waist=np.array([j for j,n in enumerate(names[:29]) if n.startswith("waist_")])
    bounds=np.array([model.m.joint(n).range for n in names[:29]])
    out=q.copy()
    out[:,7+sel]+=blend[:,None]*(source_arm[:,sel]-q[:,7+sel])
    evidence=[]
    mask=(blend>.999)
    for weight in [1.,.65,.3,.14,.06]:
        opt=Transfer(model,t,out,obj,names,0.,dict(begin_s=start,full_s=start+.32,
                      leave_s=stop-.32,finish_s=stop),waist=bool(spec.get("waist_evidence")))
        ids=opt.index
        step=opt.path(0.,0.,0.,0.,weight,targets=(xyz[ids],ori[ids]),
                      smooth_edit_only=weight<.3)
        out[np.ix_(ids,7+opt.cols)]+=step
        diff=out[:,7:36]-q[:,7:36]
        diff[:,waist]=np.clip(diff[:,waist],-.155,.155)
        out[:,7:36]=q[:,7:36]+bound_delta(q[:,7:36],diff,*bounds.T)
        p,R=ends(model,out,obj,names,active)
        err=np.linalg.norm((p-xyz)[mask],axis=-1)
        rot_err=Rotation.from_matrix((R[mask]@ori[mask].transpose(0,1,3,2)).reshape(-1,3,3)).magnitude()
        evidence.append(dict(weight=weight,xyz_max_m=float(err.max()),xyz_median_m=float(np.median(err)),
            xyz_peak_s=float(t[mask][np.argmax(err.max(1))]),max_angle_rad=float(rot_err.max()),
            angular_step_rad=float(abs(np.diff(out[:,7:36],axis=0)).max())))
        print("CORRIDOR",evidence[-1],flush=True)
    err=np.linalg.norm(p-xyz,axis=-1)
    return out,evidence,err,xyz,ori


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("assets","source-assets","source-audit","spec","output"):
        parser.add_argument("--"+k,required=True,type=Path)
    a=parser.parse_args()
    spec=json.loads(a.spec.read_text())
    b,mf,c,model,t,q,obj,names,bounds,arrays=get(a.assets,spec["recipient"])
    _,_,d,sm,st,sq,so,sn,sbounds,sa=get(a.source_assets,spec["donor"])
    assert names==sn and c["active_hands"]==d["active_hands"]
    assert c["kinematic_calibration"]==d["kinematic_calibration"]
    proof=json.loads(a.source_audit.read_text())
    assert proof["complete"] and proof["clip"]==d["clip"] and proof["task_motion_screen_passed"]
    assert proof["metrics"]["carry_contact_fraction"]>=.9
    assert digest(Path(sm.references)/"manifest.json")==proof["reference_manifest_sha256"]
    sample=command_clock(t,st,spec["sync_s"])
    src=ends(sm,sq,so,sn,c["active_hands"])
    points=np.array([spec["contact_regions"][s] for s in c["active_hands"]])
    offsets=np.array([spec.get("offset_m",{}).get(s,[0.,0.,0.]) for s in c["active_hands"]])
    assert abs(offsets).max()<=.01
    xyz,ori,move=register(st,*src,so,sample,obj,sbounds,bounds,points,offsets)
    drift=np.zeros((len(t),3))
    if "rest" in spec:
        rest=spec["rest"]
        if not rest.get("evidence"):
            raise ValueError("Stationary support requires independent evidence")
        recipient=rest_correction(t,obj,rest["recipient_s"])
        donor=rest_correction(st,so,rest["donor_s"])
        local=(donor[:,None,:]@rot(so))[:,0,:]
        mapped=interpolate(sample,st,local)[:,None,:]@rot(obj).transpose(0,2,1)
        drift=recipient-mapped[:,0,:]
        xyz+=drift[:,None,:]
    w=pulse(t,*spec["apply_s"])[:,None]
    seed=q.copy()
    seed[:,36:]=q[:,36:]+w*(interpolate(sample,st,sq[:,36:])-q[:,36:])
    solver=fit
    if spec.get("support"):
        from .support_grip_path import support_fit
        solver=support_fit
    out,steps,errors,desired,desired_r=solver(model,t,seed,obj,names,(xyz,ori),interpolate(sample,st,sq[:,7:36]),spec)
    motor=arrays["finger_joint_positions"]
    motor=motor+w*(interpolate(sample,st,sa["finger_joint_positions"])-motor)
    if spec.get("support"):
        np.testing.assert_array_equal(q[:,3:7],out[:,3:7])
        assert np.min(out[:,:3]-q[:,:3]-[-.08,-.08,-.06])> -1.e-7
        assert np.max(out[:,:3]-q[:,:3]-[.08,.08,.04])<1.e-7
    else:
        np.testing.assert_array_equal(q[:,:19],out[:,:19])
    np.testing.assert_array_equal(q[:2],out[:2])
    np.testing.assert_array_equal(q[-2:],out[-2:])
    assert abs(np.diff(out[:,7:36],axis=0)).max()<.2402
    details=dict(method=__doc__,spec=spec,steps=steps,spec_sha256=digest(a.spec),
         source_assets_sha256=digest(a.source_assets),source_audit_sha256=digest(a.source_audit),
         donor_reference_sha256=d["reference_sha256"],source_assets=str(a.source_assets.resolve()),
         parent_assets_sha256=digest(a.assets),parent_reference_sha256=c["reference_sha256"],
         registration_delta_m=move.tolist(),donor_mechanical_pass=proof["mechanical_screen_passed"],
         peak_static_grip_compensation_m=float(np.linalg.norm(drift,axis=1).max()),
         maximum_root_displacement_m=float(np.linalg.norm(out[:,:3]-q[:,:3],axis=1).max()),
         scene_and_object_fixed=True)
    export(a.output,b,mf,c,model,t,q,obj,names,arrays,out,motor,details,sample,errors,desired,desired_r)

def export(root,b,mf,c,model,t,q,obj,names,arrays,out,motor,details,sample,errors,xyz,ori):
    root.mkdir(parents=True,exist_ok=False)
    refs=root/"references";refs.mkdir()
    states=root/"states";states.mkdir()
    source=Path(b["reference_dir"])
    np.savez(root/"fit.npz",time=t,source_sample=sample,error_m=errors,target_xyz=xyz,target_R=ori)
    arrays.update(root_pose_wxyz=out[:,:7],body_joint_positions=out[:,7:36],finger_joint_positions=motor,
                  finger_physical_joint_positions=out[:,36:])
    for key in ("finger_velocity_feedforward_rad","finger_loaded_motor_offset_fraction"):
        arrays.pop(key,None)
    for v in mf["clips"]:
        dst=refs/v["reference"]
        if v is c:
            np.savez(dst,**arrays)
            v.update(reference_sha256=digest(dst),registered_grip_path=details)
            for key in ("finger_motor_reference","grasp_motion_targets","native_reference_selection",
                        "retained_native_grasp","grasp_posture_lock","native_tracking_clearance"):
                if key in v:
                    details["earlier_"+key]=v.pop(key)
        else:
            dst.symlink_to((source/v["reference"]).resolve())
    mf.update(status="Registered path hypothesis, fresh native replay required",training_started=False)
    (refs/"manifest.json").write_text(json.dumps(mf,indent=2))
    b.pop("full_pickup_validation",None)
    b.update(reference_dir=str(refs.resolve()),physics_validated=False,
             source_manifest_sha256=digest(refs/"manifest.json"),pickup_probe=dict(
                record_env_ids=list(range(mf["clips"].index(c),192,6)),
                profiles=[dict(label=f"fixed_{i}",parameters=[0.]*8,ramp=False,playback_rate=1.) for i in range(32)]))
    (root/"bundle.json").write_text(json.dumps(b,indent=2))
    validate_six_scene_references(b)
    cases=[];metrics={}
    for label,folder in [("parent",source),("candidate",refs)]:
        meta=next(v for v in json.loads((folder/"manifest.json").read_text())["clips"] if v["clip"]==c["clip"])
        m=RegisteredModel(folder,meta)
        tt,pose,prop,keys=m.load()
        np.testing.assert_array_equal(tt,t)
        np.testing.assert_array_equal(prop,obj)
        np.testing.assert_array_equal(pose,out if label=="candidate" else q)
        assert names==keys
        f=states/(c["clip"]+"_"+label+".npz")
        np.savez(f,time=t,qpos=pose,object_pose_wxyz=obj,joint_names=np.array(names))
        cases.append(dict(clip=c["clip"],label=label,motion=int(c["clip"][-2:]),data=f.name,
              data_sha256=digest(f),reference_dir=str(folder.resolve()),
              reference_manifest_sha256=digest(folder/"manifest.json"),
              kinematic_calibration=meta["kinematic_calibration"],
              termination=["Kinematic comparison, requires independent native replay"]))
        metrics[label]=audit(m,t,pose,obj,names,True)
    (states/"report.json").write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2))
    report=dict(complete=True,accepted=False,training_gate_passed=False,method=__doc__,
                clips=[dict(clip=c["clip"],evidence=details,metrics=metrics)])
    (root/"report.json").write_text(json.dumps(report,indent=2))
    print("REGISTERED",c["clip"],flush=True)


if __name__=="__main__":
    main()
