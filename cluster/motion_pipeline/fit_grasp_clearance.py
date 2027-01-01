"""Constrain the swept finger plane, or preserve the loaded grip near support.

A slot is given by a point and a thin-direction normal in the object's local
frame. Align the flexion plane of a finger with that mid-plane, using a pivot
inside the opening rather than rotating about the wrist. For load transfer,
use the relative geometry at a successful held instant as a local prior.
All proposals are offline. The object, base and stance remain independent
and a selected proposal needs an ordinary replay without a proposal bank.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .prepare_load_relief import bound_delta
from .prepare_load_transfer import Transfer, export, pulse
from .reference_diagnostics import RegisteredModel, digest


def align(p, R, anchor, axis, point, normal, offset=0., turn=1., cap=.014):
    """Bring a digit's flexion plane to the narrow axis of a passage."""
    n = normal / np.linalg.norm(normal)
    u = axis / np.linalg.norm(axis)
    if u @ n < 0.:
        u = -u
    cross = np.cross(u,n)
    d = np.linalg.norm(cross)
    angle = np.arctan2(d,u@n)
    D = Rotation.from_rotvec(cross/max(d,1.e-10)*min(.12,angle)*turn).as_matrix()
    # The wrist must rotate around the closest point on the flexion plane.
    # The offset is measured in the oriented (object-normal) convention.
    dz = (anchor-point) @ u + offset
    pivot = point + u*dz
    return pivot + D@(p-pivot) - u*np.clip(dz,-cap,cap), D@R


def passage(opt, spec, weight):
    p, r = opt.pos.copy(), opt.R.copy()
    model = opt.model
    for i in np.flatnonzero(weight):
        obj = opt.O[i]
        C = Rotation.from_quat(obj[[4,5,6,3]]).as_matrix()
        model.pose(opt.Q[i], obj, opt.names, collisions=False)
        for h,slot in spec["slots"].items():
            k = opt.active.index(h)
            j = model.m.joint(slot["hinge"]).id
            u = model.R @ model.d.xaxis[j]
            a = model.R @ model.d.xanchor[j] + model.t
            n = C @ np.array(slot["normal"], float)
            point = obj[:3] + C @ np.array(slot["center_m"]) + n * spec.get("bias_m",0.)
            p[i,k],r[i,k] = align(p[i,k],r[i,k],a,u,point,n,
                                   slot.get("offset_m",0.),spec.get("turn",1.))
    return p,r


def held(xyz, ori, obj, k, common):
    """Recover the wrists' spacing at k while preserving their shared route."""
    objR = Rotation.from_quat(obj[:,[4,5,6,3]]).as_matrix()
    D = objR @ objR[k].T
    p = obj[:,None,:3] + (xyz[k]-obj[k,:3]) @ D.transpose(0,2,1)
    p += common*(xyz-p).mean(1,keepdims=True)
    return p,D[:,None]@ori[k]


def roll_at_contact(pos, rotation, obj, anchor, turn):
    """Turn a wrist around a measured point in the object's local frame.

    A normal that runs off an edge can turn load into lateral slip. Keep
    the bracing contact still while changing the angle of the other digit.
    This defines a wrist goal. It never constrains the physical object.
    """
    a, v = np.asarray(anchor, float), np.asarray(turn, float)
    if a.shape != (3,) or v.shape != (3,) or not np.isfinite([a,v]).all():
        raise ValueError("Expected a finite contact point and rotation vector")
    frame = Rotation.from_quat(obj[:,[4,5,6,3]]).as_matrix()
    pivot = obj[:,:3] + frame @ a
    delta = frame @ Rotation.from_rotvec(v).as_matrix() @ frame.transpose(0,2,1)
    new = pivot + np.einsum("ijk,ik->ij", delta, pos-pivot)
    return new, delta @ rotation


def smooth_carrier(pos, t, width_s):
    """Remove common translation spikes, preserving relative grasp geometry."""
    dt = np.diff(t)
    if not 0. < width_s or not np.isfinite(width_s) or min(dt) <= 0.:
        raise ValueError("A positive width and regular samples are required")
    np.testing.assert_allclose(dt, np.median(dt), atol=2.e-6)
    center = pos.mean(axis=1)
    guide = gaussian_filter1d(center, width_s/np.median(dt), axis=0, mode="nearest")
    return pos + (guide-center)[:,None,:]


def fit(opt, spec):
    w = pulse(opt.t,*spec["interval_s"])
    kind = spec["kind"]
    if kind == "passage":
        p,rot = passage(opt,spec,w)
    elif kind == "hold":
        k = np.argmin(abs(opt.t-spec["anchor_s"]))
        p,rot = held(opt.pos,opt.R,opt.O,k,spec.get("retain_center",1.))
    elif kind == "shift":
        p,rot = opt.pos.copy(),opt.R.copy()
        for key,shift in spec["offsets_m"].items():
            p[:,opt.active.index(key)] += shift
    elif kind == "pivot":
        p,rot = opt.pos.copy(),opt.R.copy()
        for side,contact in spec["contacts"].items():
            i = opt.active.index(side)
            p[:,i],rot[:,i] = roll_at_contact(opt.pos[:,i], opt.R[:,i], opt.O,
                                              contact["anchor_m"], contact["turn_rad"])
    elif kind == "carrier":
        p,rot = smooth_carrier(opt.pos, opt.t, spec["width_s"]),opt.R
    elif kind == "smooth":
        p,rot = opt.pos,opt.R
    else:
        raise ValueError(kind)
    a = w[:,None,None]
    xyz = opt.pos+a*(p-opt.pos)
    rr = Rotation.from_matrix((rot@opt.R.transpose(0,1,3,2)).reshape(-1,3,3)).as_rotvec()
    rot = Rotation.from_rotvec((a*rr.reshape(xyz.shape)).reshape(-1,3)).as_matrix().reshape(rot.shape)@opt.R
    dx = opt.path(0.,0.,0.,0.,spec.get("reg",.34), targets=(xyz,rot),smooth_edit_only=kind!="smooth")
    if kind=="smooth":
        dx *= w[:,None]
    return dx


def basis(t, q, motor, opt, spec, names):
    b = np.zeros_like(q)
    f = np.zeros_like(motor)
    if spec["kind"]=="drive":
        w = pulse(t,*spec["interval_s"])
        for key,value in spec["offsets_rad"].items():
            f[:,names[29:].index(key)] = value*w
    else:
        b[np.ix_(opt.index,opt.cols)] = fit(opt,spec)
    return b,f


def read(path):
    return json.loads(path.read_text())


def bounded_drive(motor, df, lo, hi):
    # The existing compensated reference precedes the controller's soft
    # clamp. Preserve exact controls outside the edit including saturation.
    # Only values in the interior can be adjusted. Check BOTH properties.
    editable=(df!=0.)&(motor>=lo)&(motor<=hi)
    drive=np.where(editable,np.clip(motor+df,lo,hi),motor)
    np.testing.assert_array_equal(drive[~editable],motor[~editable])
    np.testing.assert_array_equal(drive[editable],np.clip(drive,lo,hi)[editable])
    return drive


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("assets","spec","output"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    b=read(a.assets)
    refs=Path(b["reference_dir"])
    mf=read(refs/"manifest.json")
    spec=read(a.spec)
    c,=[v for v in mf["clips"] if v["clip"]==spec["clip"]]
    model=RegisteredModel(refs,c)
    t,Q,O,names=model.load()
    q=Q[:,7:36]
    with np.load(refs/c["reference"]) as z:
        motor=z["finger_joint_positions"].copy()
    src=Path(spec["source_probe"]).expanduser()
    d=read(src)
    assert d["complete"] and c["reference_sha256"] in {v["reference_sha256"] for v in d["cases"]}
    limits=d["finger_target_limits_rad"]
    assert limits["names"]==names[29:]
    lo,hi=np.array(limits["lower"]),np.array(limits["upper"])
    bounds=np.array([model.m.joint(n).range for n in names[:29]])
    waist=spec.get("waist_evidence")
    wp=np.array([n.startswith("waist_") for n in names[:29]])
    start=min(v["interval_s"][0] for v in spec["axes"].values())
    stop=max(v["interval_s"][-1] for v in spec["axes"].values())
    opt=Transfer(model,t,Q,O,names,0.,dict(begin_s=start-.18,full_s=start,leave_s=stop,finish_s=stop+.18),
                 waist=bool(waist))
    a.output.mkdir(parents=True,exist_ok=False)
    proof=dict(complete=False,method=__doc__,spec=spec,spec_sha256=digest(a.spec),
               source_assets=str(a.assets.resolve()),source_sha256=digest(a.assets),
               source_probe_sha256=digest(src),clip=c["clip"],fits={},batches=[])
    axes={}
    for key,x in spec["axes"].items():
        vals=basis(t,q,motor,opt,x,names)
        axes[key]=vals
        info=dict(body_peak_rad=float(abs(vals[0]).max()),drive_peak_rad=float(abs(vals[1]).max()))
        proof["fits"][key]=info
        print("GRASP_FIT",key,info,flush=True)
    for j,bank in enumerate(spec["groups"]):
        body=[];fingers=[];recipes=[]
        design=qmc.Sobol(len(bank),scramble=True,seed=spec["seed"]+j).random_base2(5)
        for k,x in enumerate(design):
            w={key:float(v[0]+x[i]*(v[1]-v[0])) for i,(key,v) in enumerate(bank.items())}
            if k==spec["control_slot"]:
                w={key:0. for key in bank}
            db,df=[sum(value*axes[key][i] for key,value in w.items()) for i in (0,1)]
            db=np.clip(db,-.395,.395)
            db[:,wp]=np.clip(db[:,wp],-.156,.156)
            path=q+bound_delta(q,db,*bounds.T)
            drive=bounded_drive(motor,df,lo,hi)
            assert abs(np.diff(path,axis=0)).max()<.2401 and np.isfinite(drive).all()
            np.testing.assert_array_equal(path[:2],q[:2])
            np.testing.assert_array_equal(drive[:2],motor[:2])
            body.append(path)
            fingers.append(drive if df.any() else None)
            recipes.append(dict(weights=w,peak_edit_rad=float(abs(path-q).max()),
                                finger_edit_rad=float(abs(drive-motor).max())))
        proof["batches"].append(export(a.output/f"group{j}",b,mf,c,t,names,np.array(body),fingers,recipes,waist))
    proof["complete"]=True
    (a.output/"report.json").write_text(json.dumps(proof,indent=2))


if __name__=="__main__":
    main()
