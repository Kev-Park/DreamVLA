"""Did an ankle-controlled plan change real posture or merely the input?

Replay measured positions at every physics sample. Estimate motion of the
lowest material point on each sole sphere while that sphere stays within
5 mm of the floor. This separates a step from a near-surface sweep. It is
not a load-cell measurement. These diagnostics do not change task scores.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .contact_score import load_episode
from .paired_refinement import load
from .reference_diagnostics import RegisteredModel, digest


def foot_metrics(time, ankle, rotation, center, radii):
    """Follow a fixed material point over each interval, including rotation."""
    relative = np.einsum("nij,kj->nki",rotation,center)
    spheres = ankle[:,None,:]+relative
    height = spheres[:,:,2]-radii
    lowest = np.argmin(height,axis=1)
    i = np.arange(len(time)-1)
    k = lowest[:-1]
    at_floor = (height[i,k]<=.005)&(height[i+1,k]<=.005)
    p = relative[i,k].copy()
    p[:,2] -= radii[k]
    local = np.einsum("nij,ni->nj",rotation[:-1],p)
    next_xyz = np.einsum("nij,nj->ni",rotation[1:],local)+ankle[1:]
    before = ankle[:-1]+p
    distance = np.linalg.norm((next_xyz-before)[:,:2],axis=1)
    speed = distance / np.diff(time)
    return dict(min_gap_mm=float(1.e3*height.min()),
                max_gap_mm=float(1.e3*height.min(1).max()),
                seconds_near=float(np.diff(time)[at_floor].sum()),
                travel_near_mm=float(1.e3*distance[at_floor].sum()),
                peak_near_m_s=float(speed[at_floor].max(initial=0.)),
                fast_near_s=float(np.diff(time)[at_floor&(speed>.10)].sum())),height.min(1)


def trial(model, clip, target, z, metadata, sides):
    m,d = model.m,model.d
    t,q,o,names,feet,markers,lift = target
    ts = z["time"]
    bodies = [model.ankles[s] for s in sides]
    state = z["qpos"].astype(float)
    translation = (state[:,:3]-model.t)@model.R
    rotation = (Rotation.from_matrix(model.R.T)*
                Rotation.from_quat(state[:,[4,5,6,3]])).as_quat()[:,[3,0,1,2]]
    col = np.array([m.jnt_qposadr[m.joint(n).id] for n in z["joint_names"].tolist()])
    points = np.zeros((len(ts),len(bodies),3))
    rotations = np.zeros(points.shape+(3,))
    for i in range(len(ts)):
        d.qpos[:3] = translation[i]
        d.qpos[3:7] = rotation[i]
        d.qpos[col] = state[i,7:]
        mj.mj_kinematics(m,d)
        points[i] = d.xpos[bodies]
        rotations[i] = d.xmat[bodies].reshape(-1,3,3)
    points = points@model.R.T+model.t
    rotations = model.R@rotations
    ix = [metadata.index(m.body(k).name) for k in bodies]
    resid = points[z["native_link_index"]]-z["native_link_position"][:,ix]
    fk_error = float(np.linalg.norm(resid,axis=2).max()*1.e3)
    assert fk_error < .25, fk_error
    def at(x):
        return np.column_stack([np.interp(ts,t,y) for y in x.T])
    root_error = state[:,:3]-at(q[:,:3])
    object_error = z["object_pose_wxyz"][:,:3]-at(o[:,:3])
    def window(a,b):
        use = (ts>=lift+a)&(ts<=lift+b)
        if not use.any():
            return None
        drift = np.stack([points[:,j]-at(feet[:,j]) for j in range(2)],1)
        avg = lambda x: (1000*np.median(x[use],axis=0)).tolist()
        return dict(frames=int(use.sum()),root_mm=avg(root_error),feet_mm=avg(drift),
                    object_mm=avg(object_error),object_pelvis_mm=avg(object_error-root_error))
    metrics, gaps = {},[]
    for j,s in enumerate(sides):
        x,h = foot_metrics(ts,points[:,j],rotations[:,j],*markers[s])
        metrics[s] = x
        gaps.append(h)
    clearance = np.minimum(*gaps)
    return dict(foot=metrics,both_above_10mm_s=float(.005*np.sum(clearance>.010)),
                peak_lower_foot_mm=float(1.e3*clearance.max()),fk_error_mm=fk_error,
                before=window(-.40,0.),loading=window(0.,.45),rising=window(.45,1.90),
                after=window(1.90,3.),demonstrated_lift_s=float(lift))


def part(data):
    folder,refs,info,clip,rows,meta = data
    model = RegisteredModel(refs,clip)
    t,q,o,names = model.load()
    sides = ["left","right"]
    m,d = model.m,model.d
    feet = []
    for a,b in zip(q,o):
        model.pose(a,b,names,collisions=False)
        feet.append(d.xpos[[model.ankles[s] for s in sides]]@model.R.T+model.t)
    model.pose(q[0],o[0],names)
    markers = {}
    for s in sides:
        body = model.ankles[s]
        ids = [g for g in model.feet[s] if m.geom_type[g]==mj.mjtGeom.mjGEOM_SPHERE]
        # The sole spheres can have individual link names. They share
        # the ankle's rigid frame only when their weld IDs also match.
        assert len(ids)>=3
        assert all(m.body_weldid[m.geom_bodyid[g]]==m.body_weldid[body] for g in ids)
        center = (d.geom_xpos[ids]-d.xpos[body])@d.xmat[body].reshape(3,3)
        markers[s] = (center,m.geom_size[ids,0])
    target = (t,q,o,names,np.array(feet),markers,t[info["timing"]["first_lift_frame"]])
    result = []
    for r in rows:
        assert info["variants"][r["slot"]]==r["variant"]
        z = load_episode(folder,r)
        rec = trial(model,clip,target,z,meta,sides)
        rec.update(job=folder.parent.name,slot=r["slot"],clip=r["clip"],
                   sha256=r["data_sha256"],variant=r["variant"])
        result.append(rec)
    return result


def main(output,jobs,workers):
    output.mkdir(parents=True,exist_ok=False)
    result = dict(method=__doc__,complete=False,cases=[],jobs={})
    tasks = []
    for root in jobs:
        raw,audit,doc,refs,bank,file = load(root)
        assert abs(doc["physics_dt"]-.005)<1.e-8 and not doc["body_prescribed"]
        assert bank["complete"] and root.name not in result["jobs"]
        result["jobs"][root.name] = dict(report=digest(raw/"report.json"),
            scores=digest(root/"audit/scores.json"),bank=digest(file))
        for c in json.loads((refs/"manifest.json").read_text())["clips"]:
            info, = [v for v in bank["clips"] if v["clip"]==c["clip"]]
            rows = [r for r in audit["rows"] if r["clip"]==c["clip"]]
            assert len(rows)==len(info["variants"])
            tasks.append((raw,refs,info,c,rows,doc["native_link_names"]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for case in pool.map(part,tasks):
            print(case[0]["job"],case[0]["clip"],len(case),flush=True)
            result["cases"].extend(case)
    result["complete"]=True
    (output/"transfer.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("jobs",type=Path,nargs="+")
    p.add_argument("--workers",type=int,default=1)
    main(**vars(p.parse_args()))
