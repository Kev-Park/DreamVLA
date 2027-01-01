"""Refit a loaded grasp through support transfer and clearance.

The motion is the sole variable. Build a task-space target using the held
wrist/object transform just before placement. Preserve that transform as the
load settles, open, then move apart and up before retracting. Use the observed
opening time and the measured shape of the exit route, with no changes to
the independently observed object, root, floor, clock, actuators or physics.
The output is a diagnostic bank and cannot be promoted without re-simulation.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from .prepare_load_relief import bound_delta
from .prepare_load_transfer import Transfer, export, pulse, retime
from .reference_diagnostics import RegisteredModel, digest
from .refit_contact_transition import fade


def read(path):
    return json.loads(Path(path).expanduser().read_text())


def recover(probe, case_data):
    d = read(probe/"report.json")
    assert d["complete"] and d["articulation_kinematics_flushed_before_step"]
    case, = [x for x in d["cases"] if x["data"] == case_data]
    slot = case["env_id"]//6
    assert case_data == f"{case['clip']}_profile{slot}_iteration0.npz"
    assert digest(probe/case_data) == case["data_sha256"]
    bundle = read(d["assets_path"])
    assert digest(d["assets_path"]) == d["assets_sha256"]
    refs = Path(bundle["reference_dir"])
    assert digest(refs/"manifest.json") == d["reference_manifest_sha256"]
    mf = read(refs/"manifest.json")
    c = mf["clips"][case["env_id"] % 6]
    assert c["clip"] == case["clip"] and c["reference_sha256"] == case["reference_sha256"]
    world = RegisteredModel(refs, c)
    t, Q, O, names = world.load()
    settings = bundle["pickup_probe"]
    assert len(settings["profiles"]) == 32
    body = Q[:,7:36].copy()
    spec = next((v for v in settings.get("arm_reference_banks", []) if v["clip"] == c["clip"]), None)
    if spec:
        assert spec in d["unmaterialized_arm_reference_variants"]
        assert digest(spec["path"]) == spec["sha256"] and spec["reference_sha256"] == c["reference_sha256"]
        with np.load(spec["path"]) as z:
            body = z["body"][slot]
    opt = settings["profiles"][slot].get("finger_reference_variants", {}).get(c["clip"])
    fn = refs/c["reference"]
    if opt:
        assert digest(opt["path"]) == opt["sha256"]
        fn = opt["path"]
    with np.load(fn) as z:
        drive = z["finger_joint_positions"]
    with np.load(probe/case_data) as z:
        for x, y in [(body, "body_target"), (drive, "finger_controller_reference")]:
            recon = np.stack([np.interp(z["time"], t, col) for col in x.T], -1)
            assert np.max(abs(recon-z[y])) < 6.e-5, y
    return bundle, mf, world, t, Q, O, names, body, drive


def mix_rotation(a, b, weight):
    assert a.shape == b.shape
    rv = Rotation.from_matrix((b @ a.swapaxes(-2,-1)).reshape(-1,3,3)).as_rotvec()
    rv = rv.reshape(a.shape[:-1]) * weight[:,None,None]
    return Rotation.from_rotvec(rv.reshape(-1,3)).as_matrix().reshape(a.shape) @ a


def landing(u, obj, terminal, positions, bases, spec, height, reach, spread, adjust):
    """In a *moving object* frame build a stable carry, landing and clearance.

    The flight path ends on the reference's intended support, with a small
    displacement toward the final resting point. A short low-pass filter
    softens the junction. During the release the wrist pair opens along the
    grasp axis, irrespective of world yaw. Lift over the swept obstacle once
    the digits have begun to disengage. All times relative to opening.
    """
    j = np.argmin(abs(u-spec["anchor_s"]))
    k = np.argmin(abs(u))
    R = Rotation.from_quat(obj[:,[4,5,6,3]]).as_matrix()
    local = (positions[j]-obj[j,:3]) @ R[j]
    align = R[j].T @ bases[j]
    offset = terminal[:3] - obj[k,:3]
    offset[2] = 0.
    offset *= min(1., .05/max(1.e-6, np.linalg.norm(offset)))
    center = obj[:,:3].copy()
    center[k:] = center[k]
    R[k:] = R[k]
    center += fade((u+.66)/.50)[:,None] * (reach * offset)
    center[:,2] += height * fade((u+.40)/.32)
    P = local[None] @ R.swapaxes(-2,-1) + center[:,None,:]
    B = R[:,None] @ align[None]
    P = gaussian_filter1d(P, 1.55, axis=0, mode="nearest")
    rot = Rotation.from_matrix((B@B[j].swapaxes(-2,-1)).reshape(-1,3,3)).as_rotvec()
    rot = gaussian_filter1d(rot.reshape(P.shape), 1.55, axis=0, mode="nearest")
    B = Rotation.from_rotvec(rot.reshape(-1,3)).as_matrix().reshape(B.shape) @ B[j]
    # Leave the landing pose smoothly and regain the demonstrated route.
    w = pulse(u, -.76, -.34, spec["hold_s"], spec["return_s"])
    w *= adjust
    P = positions + w[:,None,None] * (P-positions)
    B = mix_rotation(bases, B, w)
    apart = positions[j] - positions[j].mean(0)
    apart[:,2] = 0.
    apart /= np.maximum(.0001, np.linalg.norm(apart, axis=1, keepdims=True))
    h = spec["outward_interval_s"]
    P += spread * pulse(u,*h)[:,None,None] * apart[None]
    P[:,:,2] += spec["lift_m"] * pulse(u,*spec["clearance_interval_s"])[:,None]
    return P, B

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("probe", "spec", "output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--case-data",required=True)
    a = p.parse_args()
    spec = read(a.spec)
    b, mf, world, t, Q, O, names, x, drive = recover(a.probe, a.case_data)
    c = world.clip
    s = c["contact_release_evidence"]["finger_opening_interval_frames"][0]/30
    q = Q[:,7:36].copy()
    Q[:,7:36] = x
    tail = spec["clearance_interval_s"][-1]
    opt = Transfer(world, t, Q, O, names, s, dict(begin_s=-.93, full_s=-.68, leave_s=tail-.18, finish_s=tail+.22))
    limits = np.array([world.m.joint(n).range for n in names[:29]])
    a.output.mkdir(parents=True,exist_ok=False)
    report = dict(complete=False, source_probe=str(a.probe.resolve()), case=a.case_data,
                  source_probe_sha256=digest(a.probe/"report.json"), spec=spec,
                  spec_sha256=digest(a.spec), clip=c["clip"], opening_s=s, method=__doc__,
                  batches=[], fits=[])
    paths = []
    # Fixed, small basis of task-space hypotheses. The last two retain
    # arm placement, but give the opening/clearance path a different route.
    for params in [(0., .35, .004, 1.), (.005, .65, .010, 1.),
                   (.009, .35, .000, .75), (-.003, .18, .012, .85),
                   (.007, .25, .006, .45), (.001, .35, .003, .55),
                   (.003, .65, .000, .78), (.001, .75, .017, 1.),
                   (.003, .00, .000, 1.), (0., .45, .018, .65),
                   (0., .00, .000, 0.), (0., .00, .009, 0.)]:
        targets = landing(opt.t-s, opt.O, O[-1], opt.pos, opt.R, spec, *params)
        dx = opt.path(0.,0.,0.,0.,.41,targets=targets)
        prop = x.copy()
        prop[np.ix_(opt.index,opt.cols)] += dx
        prop = q + bound_delta(q,np.clip(prop-q,-.394,.394),*limits.T)
        fit = dict(height_m=params[0],reach=params[1],spread_m=params[2],adjust=params[3],
                   peak_edit_rad=float(abs(prop-q).max()), peak_step_rad=float(abs(np.diff(prop,axis=0)).max()))
        assert fit["peak_step_rad"] < .2401
        paths.append(prop)
        report["fits"].append(fit)
        print("SETTLE",fit,flush=True)
    for group in range(2):
        recipes=[]; body=[]; fingers=[]
        for k,v in enumerate(qmc.Sobol(4,scramble=True,seed=28141+group).random_base2(5)):
            i,k2 = (k%len(paths),int(v[0]*len(paths)))
            w = 0. if group == 0 and k<len(paths) else float(v[1])
            advance = 0. if group == 0 else float((v[2]-.5)*.16)
            factor = 1. if group==0 else .86+.14*v[3]
            proposed = x+factor*((1.-w)*(paths[i]-x)+w*(paths[k2]-x))
            body.append(proposed)
            fingers.append(retime(t,drive,s,advance))
            recipes.append(dict(first=i,second=k2,weight=w,extent=factor,advance_s=advance))
        report["batches"].append(export(a.output/f"group{group}",b,mf,c,t,names,np.asarray(body),fingers,recipes))
    report["complete"] = True
    (a.output/"report.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
