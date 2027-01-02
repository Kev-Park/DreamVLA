"""Separate a joint bound from a missed IK branch in a registration study.

Compare the same targets at closure, mid-grasp and first lift. Locking the
first axis moves the target into the shoulder frame. Locking the last axis
removes a rotation from the tool frame. Either leaves a constant six-axis
chain that SSIK can prepare once. Validate the factorizations against the
seven-axis FK and verify every accepted pose with the independent model.
Only diagnostics are saved. No sample replaces a command or a free rollout.
"""
import argparse
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation
import ssik

from .confirm_commands import checked, lookup, put, read, take
from .reference_diagnostics import RegisteredModel, digest
from .ssik_arms import chain, local_pose, numerical
from .ssik_sequence import frame_error


def ends(m, names, cols, limits):
    frames = np.tile(np.eye(4), (8,1,1))
    axes = []
    for i, col in enumerate(cols):
        joint = m.m.joint(names[col-7])
        body = int(joint.bodyid[0])
        assert np.linalg.norm(joint.pos)<1.e-8
        frames[i,:3,:3] = Rotation.from_quat(m.m.body_quat[body,[1,2,3,0]]).as_matrix()
        frames[i,:3,3] = m.m.body_pos[body]
        axes.append(joint.axis.copy())
    out = {}
    for pivot in (0,6):
        rem = np.delete(np.arange(7),pivot)
        # The last zero-pose transform is the tool offset from joint 6.
        ref = frames[1:] if pivot==0 else frames[:-1]
        sub = ssik.Manipulator.from_transforms(ref,np.asarray(axes)[rem],limits=limits[rem])
        def reduce_pose(goal, value, pivot=pivot):
            turn = np.eye(4)
            turn[:3,:3] = Rotation.from_rotvec(axes[pivot]*value).as_matrix()
            if pivot==0:
                return np.linalg.inv(frames[0]@turn)@goal
            return goal@turn.T
        out[pivot] = (rem, sub, reduce_pose)
    return out


def samples(seed, pivot, limits):
    return np.unique(np.clip(seed[pivot]+np.array([0.,-.015,.015]), *limits[pivot]))


def probe(model, side, names, q, obj, base, frames, offsets):
    arm, cols, limits = chain(model, side, names)
    torso = model.m.body("torso_link").id
    wrist = model.m.body(side+"_wrist_yaw_link").id
    dofs = [model.m.jnt_dofadr[model.m.joint(names[i-7]).id] for i in cols]
    split = ends(model, names, cols, limits)
    rows = []
    for i in frames:
        model.pose(q[i],obj[i],names,collisions=False)
        origin = local_pose(model,side)
        axes = model.R@model.d.xmat[torso].reshape(3,3)
        x = q[i,cols]
        assert np.max(abs(arm.fk(x)-origin))<1.e-5
        for lock,(rem,sub,reduce) in split.items():
            assert np.max(abs(sub.fk(x[rem])-reduce(origin,x[lock])))<1.e-5
        lo = np.maximum(-.12,np.maximum(limits[:,0]-x,-.39999-base[i,cols-7]))
        hi = np.minimum(.12,np.minimum(limits[:,1]-x,.39999-base[i,cols-7]))
        assert (hi>lo).all() and lo.max()<.0011 and hi.min()>-.0011
        bounds = np.column_stack((x+lo,x+hi))
        jac = np.zeros((6,model.m.nv))
        mj.mj_jacBody(model.m,model.d,jac[:3],jac[3:],wrist)
        jac = jac[:,dofs]
        jac[3:] *= .18
        a = np.vstack((jac,.029*np.eye(7)))
        pivot = int(np.argmax(abs(np.linalg.svd(jac,full_matrices=True)[2][-1])))
        for xy in offsets:
            disp = -np.r_[xy,0.]
            goal = origin.copy()
            goal[:3,3] += axes.T@disp
            rhs = np.r_[model.R.T@disp,np.zeros(10)]
            t0 = perf_counter()
            fit = lsq_linear(a,rhs,bounds=(lo,hi),method="bvls")
            assert fit.success
            seed = np.clip(x+fit.x,*limits.T)
            solvers = dict(linear=([seed],perf_counter()-t0))
            for label,lim in (("numerical",bounds),("physical_limits",limits)):
                before = perf_counter()
                cfg = numerical(arm,lim,goal,seed)
                solvers[label] = ([cfg],perf_counter()-before)
            before = perf_counter()
            native = arm.solve(goal,lock_idx=pivot,lock_samples=samples(seed,pivot,limits),
                               q_seed=seed,respect_limits=True,allow_rescue=False)
            solvers["seven"] = ([np.asarray(v.q) for v in native], perf_counter()-before)
            for lock,(rem,sub,reduce) in split.items():
                before = perf_counter()
                config = []
                for yaw in samples(seed,lock,limits):
                    target = reduce(goal,yaw)
                    for v in sub.solve(target,q_seed=seed[rem],respect_limits=True,
                                       allow_rescue=False,native=True):
                        vals = seed.copy()
                        vals[lock], vals[rem] = yaw, v.q
                        config.append(vals)
                solvers["lock%d"%lock] = (config,perf_counter()-before)
            tested = {}
            for name,(guesses,elapsed) in solvers.items():
                inside = 0
                errors = []
                for y in guesses:
                    if not np.isfinite(y).all():
                        continue
                    lim = limits if name=="physical_limits" else bounds
                    if (y<lim[:,0]-1.e-7).any() or (y>lim[:,1]+1.e-7).any():
                        continue
                    inside += 1
                    config = q[i].copy()
                    config[cols] = y
                    model.pose(config,obj[i],names,collisions=False)
                    pred = local_pose(model,side)
                    assert np.max(abs(pred-arm.fk(y)))<1.e-5
                    ep,er = frame_error(pred,goal)
                    errors.append((float(1000*ep),float(er)))
                tested[name] = dict(proposals=len(guesses), within_bounds=inside, solve_ms=elapsed*1000,
                    exact=any(ep<=.01 and er<=1.e-5 for ep,er in errors),
                    best_mm=min((ep for ep,er in errors),default=None),
                    nearest_rad=min((er for ep,er in errors),default=None))
            rows.append(dict(frame=int(i),pivot=pivot,xy_mm=(xy*1.e3).tolist(),methods=tested))
    return dict(solvers=[str(arm.solver_name)]+[str(v[1].solver_name) for v in split.values()], cases=rows)


def main(bundle,frozen,output):
    root=read(frozen/"bank.json")
    assert root["complete"]
    refs=Path(read(bundle)["reference_dir"])
    manifest=checked(refs/"manifest.json",root["manifest_sha256"])
    output.mkdir(parents=True,exist_ok=False)
    meta=dict(bundle=digest(bundle),arm_bank=digest(frozen/"bank.json"),method=__doc__,
              version=ssik.__version__, clips={})
    angle=np.arange(8)*np.pi/4
    offsets=np.concatenate([np.zeros((1,2))]+[r*np.column_stack([np.cos(angle),np.sin(angle)])
                                            for r in (.003,.006,.009)])
    for c in manifest["clips"]:
        row=lookup(root["clips"],c["clip"])
        if not row["selected"]:
            continue
        base,_,keys,_,h=take(frozen,row,"paired")
        assert h==row["selection"]["command_sha256"]
        model=RegisteredModel(refs,c)
        _,q,obj,names=model.load()
        assert names[:29]==keys["names"].tolist()
        q=q.astype(float)
        q[:,7:36]+=base
        a,b=[int(row["timing"][key]) for key in ("closure_frame","first_lift_frame")]
        assert 0<a<a+1<b<len(q)
        for side in c["active_hands"]:
            data=probe(model,side,names,q,obj,base,[a,(a+b)//2,b],offsets)
            meta["clips"].setdefault(c["clip"],{})[side]=data
            print(c["clip"],side,data["solvers"],flush=True)
            for solver in data["cases"][0]["methods"]:
                records=[r["methods"][solver] for r in data["cases"] if any(r["xy_mm"])]
                print(solver, sum(r["exact"] for r in records),len(records),
                      "median ms",np.median([r["solve_ms"] for r in records]),flush=True)
    assert meta["clips"]
    put(output/"report.json",dict(meta,complete=True))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("bundle","frozen","output"):
        ap.add_argument(key,type=Path)
    main(**vars(ap.parse_args()))
