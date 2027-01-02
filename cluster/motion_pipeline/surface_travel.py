"""Check the free approach against the whole registered room at every physics step.

This is a geometric test for skimming, independent of the pickup score. Track
the *same material point* on the nearest digit over each 5 ms interval and
project its relative displacement into the tangent plane at the start. Sum
only while that exact surface pair remains in the distance band at both ends.
Also measure all near-surface time, including changes in the nearest pair.
A kinematic estimate through a proxy surface does not prove frictional slip.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .contact_score import hand_body
from .paired_refinement import load
from .reference_diagnostics import RegisteredModel, digest


def tangent(point, normal, u, v):
    # At time 0 the witness pair may have a small signed separation. The
    # point's trajectory is expressed relative to the moving second geometry.
    # This also works for the usual fixed obstacle. Avoid differencing the
    # nearest points, which generally change material coordinates.
    p0, A0, o0, B0 = u
    p1, A1, o1, B1 = v
    world = p1 + A1 @ (A0.T @ (point-p0))
    disp = B0 @ (B1.T @ (world-o1)) - (point-o0)
    return float(np.linalg.norm(disp - normal*np.dot(disp,normal)))


def probe(robot, c):
    m,d=robot.m,robot.d
    active=np.array([g for g in range(m.ngeom) if robot.enabled(g)
                     and hand_body(m.body(m.geom_bodyid[g]).name,c)],dtype=int)
    room=np.array([g for g in range(m.ngeom) if robot.enabled(g) and robot.kinds[g]=="room"],dtype=int)
    assert len(active) and len(room)
    labels={v.get("geom_name"):v["node"] for v in json.loads(
        (Path(robot.scene).parent/"collision_scene_receipt.json").read_text())["parametric_room_proxy_coverage"]}
    reach=m.geom_rbound[active]
    assert (reach>0.).all()
    moving=bool(np.any(m.geom_bodyid[room]!=0))
    planes=m.geom_type[room]==mj.mjtGeom.mjGEOM_PLANE
    limit=.05

    def transform(a,b):
        return (d.geom_xpos[a].copy(),d.geom_xmat[a].reshape(3,3).copy(),
                d.geom_xpos[b].copy(),d.geom_xmat[b].reshape(3,3).copy())

    def measure(z,close):
        t=z["time"]
        ids=np.flatnonzero(t<close)
        assert len(ids) and np.max(np.abs(np.diff(t)-.005))<1.e-5
        q,o,names=z["qpos"],z["object_pose_wxyz"],z["joint_names"].tolist()
        prev=None
        path=[]
        for i in ids:
            robot.pose(q[i],o[i],names)
            if not i or moving:
                R=d.geom_xmat[room].reshape(-1,3,3)
                center=d.geom_xpos[room]+(R@m.geom_aabb[room,:3,None])[...,0]
                ext=(np.abs(R)@m.geom_aabb[room,3:,None])[...,0]
                lo,hi=center-ext,center+ext
            x=d.geom_xpos[active,None,:]
            outside=np.maximum(0.,np.maximum(lo-x,x-hi))
            pairs=np.nonzero(((outside**2).sum(-1)<=(reach[:,None]+limit+1.e-7)**2)|planes)
            gap,a,b=limit,None,None
            for u,v in zip(*pairs):
                ga,gb=int(active[u]),int(room[v])
                val=mj.mj_geomDistance(m,d,ga,gb,limit,None)
                if val<gap:
                    gap,a,b=val,ga,gb
            distance=gap*1000
            name=labels.get(m.geom(b).name,m.geom(b).name) if b is not None else None
            link=m.body(m.geom_bodyid[a]).name if a is not None else None
            speed=None
            if prev is not None:
                olda,oldb,point,normal,old=prev
                dist=mj.mj_geomDistance(m,d,olda,oldb,limit,None)
                if normal is not None:
                    speed=(dist*1000,tangent(point,normal,old,transform(olda,oldb))*1000)
            path.append((float(t[i]),distance,link,name,speed))
            prev=None
            if distance<15.:
                witness=np.zeros(6)
                g=mj.mj_geomDistance(m,d,a,b,limit,witness)
                assert abs(g-gap)<1.e-7 and np.isfinite(witness).all()
                direction=witness[3:]-witness[:3]
                norm=np.linalg.norm(direction)
                normal=direction/norm if norm>1.e-8 else None
                prev=(a,b,witness[:3],normal,transform(a,b))
        result=dict(samples=len(path),first_s=path[0][0],last_s=path[-1][0])
        j=min(range(len(path)),key=lambda i:path[i][1])
        time,gap,link,node,_=path[j]
        result.update(closest_s=time if link else None,min_mm=gap,closest_link=link,closest_node=node)
        for band in (0,2,15):
            mask=np.array([g<band for _,g,*_ in path])
            seg=np.flatnonzero(np.diff(np.r_[0,mask,0].astype(int))).reshape(-1,2)
            travel=[speed[1] for i,(*_,speed) in enumerate(path)
                    if i and mask[i-1] and speed is not None and speed[0]<band]
            result[str(band)]=dict(duration_s=float(mask.sum()*.005),material_travel_mm=sum(travel),
                measured_steps=len(travel),peak_speed_m_s=max(travel,default=0.)/5.,
                continuous_s=max((int(b-a)*.005 for a,b in seg),default=0.),
                intervals_s=[[path[a][0],path[b-1][0]] for a,b in seg])
        return result
    return measure


def block(task):
    results,refs,c,rows=task
    measure=probe(RegisteredModel(refs,c),c)
    records=[]
    for row in rows:
        p=results/row["data"]
        assert digest(p)==row["data_sha256"]
        with np.load(p,allow_pickle=False) as z:
            v=measure(z,row["preclose_motion_time_s"])
        records.append(dict(v,job=results.parent.name,clip=c["clip"],slot=row["slot"],
                            variant=row["variant"],sha256=row["data_sha256"]))
    return records


def check():
    I=np.eye(3)
    ex,ey,ez=I
    zero=np.zeros(3)
    R=np.array([ey,-ex,ez]).T
    base=(zero,I,zero,I)
    test=lambda a,b: tangent(ex,ez,base,(a,I,b,I))
    assert test(ez,zero)==0 and test(ey,ey)==0 and test(ex,zero)==1
    assert abs(tangent(ex,ez,base,(zero,R,zero,I))-2**.5)<1.e-12
    assert tangent(ex,ez,base,(ex,R,ex,R))==0


def main(output,jobs,clips,workers):
    check()
    output.mkdir(exist_ok=False,parents=True)
    summary=dict(method=__doc__,cases=[],jobs={},complete=False)
    tasks=[]
    for root in jobs:
        results,score,doc,refs,prior,_=load(root)
        assert doc["physics_dt"]==.005 and not doc["body_prescribed"] and not doc["disabled_colliders"]
        assert len(doc["cases"])==len(score["rows"]) and root.name not in summary["jobs"]
        summary["jobs"][root.name]=dict(report=digest(results/"report.json"),audit=digest(root/"audit/scores.json"))
        allclips=json.loads((refs/"manifest.json").read_text())["clips"]
        if clips:assert set(clips).issubset(c["clip"] for c in allclips)
        for c in allclips:
            key=c["clip"]
            if clips and key not in clips:continue
            rows=[r for r in score["rows"] if r["clip"]==key]
            spec,=[x for x in prior["clips"] if x["clip"]==key]
            assert len(rows)==len(spec["variants"]) and rows
            for r in rows:
                assert spec["variants"][r["slot"]]==r["variant"]
                assert r["reference_sha256"]==c["reference_sha256"]
            # Each chunk reuses the registered geometry on the same process.
            for i in range(0,len(rows),8):
                tasks.append((results,refs,c,rows[i:i+8]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,b in enumerate(pool.map(block,tasks)):
            summary["cases"].extend(b)
            print(i+1,len(tasks),b[0]["job"],b[0]["clip"],flush=True)
    summary["complete"]=True
    (output/"sweep.json").write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("jobs",type=Path,nargs="+")
    p.add_argument("--clips",nargs="+")
    p.add_argument("--workers",type=int,required=True)
    main(**vars(p.parse_args()))
