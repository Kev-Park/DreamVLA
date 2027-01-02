"""Test object-relative registration when the initial planar offset is known.

The experiment supplies the start displacement to an offline planner only.
It never reads the outcomes of any shifted trial. Keep the original body
command, drive targets and clock as one condition. Independently compare
a damped linearized wrist translation and SSIK on the same wrist targets.
A fourth condition uses the original demonstration. All four use identical
start poses within each slot and the same free-body simulator.
"""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation
import ssik

from .balanced_commands import balanced
from .confirm_commands import COMMON, ROLES, checked, lookup, put, read, take
from .freeze_commands import content
from .placement_table import offsets
from .reference_diagnostics import RegisteredModel, digest
from .ssik_arms import chain, local_pose
from .support_margin import stance_evidence


LABELS = ("control", "fixed", "linear", "ssik")
# Eight azimuths per ring. Held back from the earlier 22.5 + 45k degree screen.
RINGS_MM = (0, 3, 6, 9)


def assignments(rng, selected):
    xy, roles = [], []
    for radius in RINGS_MM:
        theta = rng.permutation(8)*np.pi/4
        xy.append(.001*radius*np.column_stack([np.cos(theta), np.sin(theta)]))
        roles.append(balanced(LABELS, 8, rng))
    order = rng.permutation(32)
    shifts = np.concatenate(xy)[order]
    return shifts if selected else 0*shifts, np.concatenate(roles, axis=1)[:, order]


def connect(x, lo, hi):
    """Damp transitions at locked joints. Recheck the realized wrist separately."""
    y = np.clip(gaussian_filter1d(x, 1.15, axis=0, mode="nearest"), lo, hi)
    speed = np.max(np.abs(np.diff(y, axis=0)))
    accel = np.max(np.abs(np.diff(y, n=2, axis=0)))
    # Keep the parent at the reset. The transition starts after one second.
    assert not y[:31].any()
    scale = min(1., .020/max(speed, 1.e-9), .008/max(accel, 1.e-9))
    return y*scale, float(scale)


def fit(m, side, t, q, obj, names, base, xy, close, lift):
    arm, cols, limits = chain(m, side, names)
    wrist = m.m.body(side+"_wrist_yaw_link").id
    torso = m.m.body("torso_link").id
    dofs = [m.m.jnt_dofadr[m.m.joint(names[j-7]).id] for j in cols]
    # Reject infeasible changes inside the solve. Do not force a pre-existing
    # deviation to jump to a bound when the displacement is zero.
    lo = np.maximum(-.12, np.maximum(limits[:, 0]-q[:, cols], -.39999-base[:, cols-7]))
    hi = np.minimum(.12, np.minimum(limits[:, 1]-q[:, cols], .39999-base[:, cols-7]))
    assert np.max(lo) < .0011 and np.min(hi) > -.0011
    lo, hi = np.minimum(lo, 0.), np.maximum(hi, 0.)
    x = np.zeros((2, len(t), len(cols)))
    assert t[close] > t[31]+.5 and 0 < close < lift < len(t)
    start = max(t[36], t[close]-1.25)
    end = t[close] - min(.29, .25*(t[close]-start))
    assert end > start
    u = np.clip((t-start)/(end-start), 0., 1.)
    u = u*u*(3.-2.*u)
    disp = -np.r_[xy, 0.]
    solved = 0
    tests = []
    for i in np.flatnonzero(u > 0):
        m.pose(q[i], obj[i], names, collisions=False)
        target = local_pose(m, side)
        assert np.max(np.abs(arm.fk(q[i, cols])-target)) < 1.e-5
        rot = m.R @ m.d.xmat[torso].reshape(3,3)
        target[:3,3] += rot.T @ (u[i]*disp)
        jac = np.zeros((6, m.m.nv))
        mj.mj_jacBody(m.m, m.d, jac[:3], jac[3:], wrist)
        J = jac[:, dofs].copy()
        J[3:] *= .18
        a = np.vstack((J, .029*np.eye(len(cols))))
        b = np.r_[m.R.T @ (u[i]*disp), np.zeros(10)]
        # The bounds can be active, for example at a shoulder near its limit.
        valid = hi[i]-lo[i] > 1.e-8
        if valid.any():
            result = lsq_linear(a[:,valid], b, bounds=(lo[i,valid], hi[i,valid]), method="bvls")
            assert result.success
            x[0,i,valid] = result.x
        nominal = q[i,cols]
        seed = np.clip(nominal+x[0,i], *limits.T)
        tangent = np.linalg.svd(J,full_matrices=True)[2][-1]
        pivot = int(np.argmax(abs(tangent)))
        lock = seed[pivot] + np.array([0., -.015, .015])
        lock = np.unique(np.clip(lock, *limits[pivot]))
        candidates = arm.solve(target, lock_idx=pivot, lock_samples=lock, q_seed=seed,
                               respect_limits=True, allow_rescue=False)
        proposals = []
        for c in candidates:
            step = np.asarray(c.q)-nominal
            if not np.isfinite(step).all() or (step < lo[i]-1.e-8).any() or (step > hi[i]+1.e-8).any():
                continue
            if np.max(abs(arm.fk(nominal+step)-target)) < 1.e-5:
                proposals.append(step)
        # No hidden numerical fallback for the SSIK condition. If all its
        # samples miss the bounds, use zero change at that interpolation knot.
        if proposals:
            x[1,i] = min(proposals, key=lambda v: np.linalg.norm(v-x[0,i]))
            solved += 1
    for i in range(1, len(t)):
        if not u[i] and not u[min(i+5, len(t)-1)]:
            continue
        for f in (.5, 1.):
            pose = q[i].copy()
            pose[7:] = (1-f)*q[i-1,7:]+f*q[i,7:]
            flip = -1. if q[i-1,3:7]@q[i,3:7] < 0 else 1.
            pose[3:7] = (1-f)*q[i-1,3:7]+f*q[i,3:7]*flip
            pose[3:7] /= np.linalg.norm(pose[3:7])
            m.pose(pose, obj[i], names, collisions=False)
            g = local_pose(m, side)
            rot = m.R @ m.d.xmat[torso].reshape(3,3)
            g[:3,3] += rot.T @ (((1-f)*u[i-1]+f*u[i])*disp)
            tests.append((i, f, pose, g))
    out = {}
    for label, raw in zip(("linear", "ssik"), x):
        y, scale = connect(raw, lo, hi)
        err = []
        for i, f, pose, g in tests:
            corrected = pose.copy()
            corrected[cols] += (1-f)*y[i-1]+f*y[i]
            m.pose(corrected, obj[i], names, collisions=False)
            got = local_pose(m, side)
            angle = Rotation.from_matrix(got[:3,:3] @ g[:3,:3].T).magnitude()
            err.append([1000*np.linalg.norm(got[:3,3]-g[:3,3]), angle])
        grip = [v for v, (i, f, *_) in zip(err, tests) if close <= i <= lift]
        assert grip and np.isfinite(err).all()
        meta = dict(side=side, samples=int((u>0).sum()), ssik_hits=solved if label=="ssik" else None,
                    peak_rad=float(abs(y).max()), scale=scale, checks=len(err),
                    max_mm=float(np.max(err,axis=0)[0]), max_angle_rad=float(np.max(err,axis=0)[1]),
                    median_grasp_mm=float(np.median(grip,axis=0)[0]),
                    added_speed_rad_s=float(30*np.max(abs(np.diff(y,axis=0)))))
        out[label] = (cols-7, y, meta)
    return out


def main(bundle, frozen, prior, output, seed):
    src = read(frozen/"bank.json")
    refs = Path(read(bundle)["reference_dir"])
    manifest = checked(refs/"manifest.json", src["manifest_sha256"])
    proof = read(bundle)["full_pickup_validation"]
    assert digest(proof["path"]) == proof["sha256"]
    assert src["complete"] and not src.get("online")
    common = {k:src[k] for k in COMMON}
    rng = np.random.default_rng(seed)
    meta = dict(seed=seed, copies=32, method=__doc__, conditions=LABELS, ssik_version=ssik.__version__,
                origin=digest(frozen/"bank.json"), bundle_sha256=digest(bundle), angles_deg=list(range(0,360,45)))
    output.mkdir(parents=True,exist_ok=False)
    docs = [dict(common, complete=True, clips=[], period=j+1, registration=meta) for j in range(4)]
    paths = [output/("period%d"%(i+1)) for i in range(4)]
    for path in paths:
        path.mkdir()
    for c in manifest["clips"]:
        clip = c["clip"]
        row = lookup(src["clips"],clip)
        control = take(frozen,row,"control")
        base, drive, names, clock, h = take(frozen,row,"paired")
        assert h==row["selection"]["command_sha256"]
        assert all(np.array_equal(v,control[2][k]) for k,v in names.items())
        enabled = row["selected"]
        shifts, orders = assignments(rng,enabled)
        evidence = stance_evidence(prior,common["manifest_sha256"],clip) if enabled else {}
        cache = {}
        if enabled:
            assert len({v["job"] for v in evidence["arm_only"]})>=2
            m = RegisteredModel(refs,c)
            t, q, obj, joints = m.load()
            assert np.array_equal(names["names"], joints[:29])
            assert c["active_hands"] == row["active_hands"]
            q = q.astype(float)
            q[:,7:36] += base
            for i, xy in enumerate(shifts):
                if not xy.any():
                    continue
                for label in LABELS[2:]:
                    cache[i,label] = (base.copy(), [])
                for side in row["active_hands"]:
                    proposals = fit(m,side,t,q,obj,joints,base,xy,
                                    row["timing"]["closure_frame"],row["timing"]["first_lift_frame"])
                    for label,(cols,y,checks) in proposals.items():
                        x, record = cache[i,label]
                        x[:,cols] += y
                        record.append(checks)
        else:
            assert h==control[-1]
        for path, doc, roles in zip(paths,docs,orders):
            trial = {k:row[k] for k in ROLES}
            trial.update(variants=[], initial_xy_m={}, placement_evidence=evidence,
                         condition={}, support_ik={}, settle_time_s={}, selected=enabled)
            arms, hands = [], []
            for i, (role,xy) in enumerate(zip(roles,shifts)):
                role = str(role)
                label = role if not xy.any() else "%s_s%02d"%(role,i)
                planning = []
                if role=="control":
                    x, motor, _, times, key = control
                else:
                    x, planning = cache.get((i,role),(base, []))
                    motor, times = drive, clock
                    assert np.max(abs(x))<=.4 and not (x[:31]-base[:31]).any()
                    key = content(x,motor,times)
                trial["variants"].append(label)
                trial["condition"][label] = dict(role=role,command_sha256=key,planning=planning)
                trial["initial_xy_m"][label] = xy.tolist()
                trial["support_ik"][label] = row["support_ik"]["control" if role=="control" else "paired"]
                if times is not None:
                    trial["settle_time_s"][label] = times
                arms.append(x)
                hands.append(motor)
            file = path/row["file"]
            assert file.parent.resolve()==path.resolve() and not file.exists()
            np.savez(file, **names, delta=np.stack(arms), motor=np.stack(hands))
            trial["sha256"] = digest(file)
            doc["clips"].append(trial)
        for label in LABELS[2:]:
            rows = [r for (i,k),(x,rr) in cache.items() if k==label for r in rr]
            if rows:
                print(clip,label,len(rows),"grasp median mm",np.median([r["median_grasp_mm"] for r in rows]),
                      "max rad",max(r["peak_rad"] for r in rows), flush=True)
    starts = [offsets(doc,32) for doc in docs]
    assert all(np.array_equal(s,starts[0]) for s in starts)
    records = []
    for doc,path in zip(docs,paths):
        file = path/"bank.json"
        put(file,doc)
        rec = dict(path=str(file.resolve()),sha256=digest(file))
        put(path/"study.json",dict(copies=32, checkpoints=["4999"],command_bank=rec))
        records.append(rec)
    put(output/"plan.json",dict(meta,banks=records))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle","frozen","prior","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--seed",type=int,required=True)
    main(**vars(parser.parse_args()))
