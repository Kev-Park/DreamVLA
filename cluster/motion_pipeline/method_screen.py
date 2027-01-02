"""Compare exploratory playback with the complete collision model and source camera.

Read-only measurement. No process gets a pass for being the least bad in a
group. Source-pixel error uses the saved human joint estimates as a diagnostic
of motion, not ground truth robot poses. Keep raw and displacement error
separate to expose embodiment and registration differences.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import mujoco as mj
import numpy as np

from .contact_score import hand_body
from .paired_physics_audit import block
from .reference_diagnostics import digest, RegisteredModel
from .paired_refinement import load


def video_space(refs,c):
    def verified(name):
        p,=[Path(k) for k in c["capture_inputs"] if Path(k).name==name]
        assert digest(p)==c["capture_inputs"][str(p)]
        return p
    camera=json.loads(verified("audit.json").read_text())["camera"]
    eye=np.array(camera["position"])
    R=np.array(camera["camera_to_world_rotation"])
    K=np.array(camera["intrinsics"])
    with np.load(verified("view_inputs.npz"),allow_pickle=False) as x:
        observed=x["camera_joints"].astype(float)
        calibration=x["K"].astype(float)
    assert observed.shape[1:]==(22,3)
    p=observed@calibration.transpose(0,2,1)
    assert np.isfinite(p).all() and p[:,:,2].min()>.01
    uv=p[:,:,:2]/p[:,:,2:3]
    with np.load(refs/c["reference"]) as x:
        t=x["time"]
        source=x["source_video_time_s"] if "source_video_time_s" in x else t
    assert np.min(np.diff(source))>=-1.e-5 and source[0]>=-1.e-5
    def compare(z,labels,s):
        ti=z["time"][z["native_link_index"]]
        u=np.interp(ti,t,source)*30.
        # Skip extra terminal hold, avoiding reads beyond the camera sequence.
        valid=(u<=len(uv)-1+.01)&(ti<=t[-1]+.01)
        u=u.clip(0,len(uv)-1)
        a=np.floor(u).astype(int)
        b=np.minimum(a+1,len(uv)-1)
        human=uv[a]+(uv[b]-uv[a])*(u-a)[:,None,None]
        result=dict(sample_count=int(valid.sum()),source_frames=len(uv))
        reach=valid & (ti>=s-2.05) & (ti<s-.32)
        for name,key,index in (("wrist","wrist_yaw",20),("elbow","elbow",18),("knee","knee",4)):
            sides=c["active_hands"] if key!="knee" else ["left","right"]
            ids=[labels.index(d+"_"+key+"_link") for d in sides]
            h=human[:,[index+int(d=="right") for d in sides]]
            camera=(z["native_link_position"][:,ids]-eye)@R@K.T
            assert camera[:,:,2].min()>.005
            robot=camera[:,:,:2]/camera[:,:,2:3]
            delta=robot-h
            dist=np.linalg.norm(delta,axis=2)
            change=np.linalg.norm(delta-delta[:1],axis=2)
            close=valid & (abs(ti-s)<.37)
            result[name]=dict(raw_px=float(np.mean(dist[valid])),
                displacement_px=float(np.mean(change[valid])),
                p95_px=float(np.percentile(dist[valid],95)),
                approach_samples=int(reach.sum()),
                approach_px=float(np.mean(dist[reach])) if reach.any() else None,
                approach_below_px=float(np.mean(delta[reach,:,1])) if reach.any() else None,
                near_contact_px=float(np.mean(dist[close])) if close.any() else None)
        return result
    return compare


def table_probe(model,c):
    """Measure the active hand's table separation in the free approach.

    This is a signed geometric gap to the actual collider, including its
    sides. Near a surface need not imply sliding or bearing a load.
    """
    scene=json.loads((Path(model.scene).parent/"collision_scene_receipt.json").read_text())
    names=[v["geom_name"] for v in scene["parametric_room_proxy_coverage"] if v["node"]=="tabletop"]
    if not names:
        return lambda z,s: None
    tabs=[model.m.geom(n).id for n in names]
    hand=[i for i in range(model.m.ngeom) if model.enabled(i) and
          hand_body(model.m.body(model.m.geom_bodyid[i]).name,c)]
    assert hand
    def gaps(z,s):
        ts=z["time"]
        ids=np.flatnonzero((ts>=s-2.05)&(ts<s-.32))[::4]
        if not len(ids):
            return None
        q,o,order=z["qpos"],z["object_pose_wxyz"],z["joint_names"].tolist()
        dist=[]
        for i in ids:
            model.pose(q[i],o[i],order)
            dist.append(min(mj.mj_geomDistance(model.m,model.d,a,b,.50,None)
                         for a in hand for b in tabs))
        d=np.asarray(dist)*1000
        return dict(first_s=float(ts[ids[0]]),last_s=float(ts[ids[-1]]),samples=len(ids),
                    min_mm=float(d.min()),p25_mm=float(np.percentile(d,25)),
                    median_mm=float(np.median(d)),fraction_below_15mm=float((d<15).mean()),
                    closest_s=float(ts[ids[np.argmin(d)]]),capped_at_mm=500.)
    return gaps


def room_probe(model, c):
    """All static colliders from reset to closure, sampled at control rate.

    Distance is capped at 50 mm. Travel denotes the distance traveled by the
    origin of the same closest link while within 2 mm. It is a cue to inspect
    the original movie, not a measurement of frictional slip.
    """
    m, d = model.m, model.d
    active = np.array([g for g in range(m.ngeom) if model.enabled(g)
                       and hand_body(m.body(m.geom_bodyid[g]).name,c)],dtype=int)
    room = np.array([g for g in range(m.ngeom) if model.enabled(g) and model.kinds[g]=="room"],dtype=int)
    assert len(room) and len(active)
    label = {v.get("geom_name"):v["node"] for v in json.loads(
        (Path(model.scene).parent/"collision_scene_receipt.json").read_text())["parametric_room_proxy_coverage"]}
    reach = m.geom_rbound[active]
    assert (reach>0).all()
    dynamic = bool(np.any(m.geom_bodyid[room]!=0))
    limit = .05
    def gaps(z,s):
        ts=z["time"]
        ids=np.flatnonzero(ts<s)[::4]
        assert len(ids)>0
        q,o,order=z["qpos"],z["object_pose_wxyz"],z["joint_names"].tolist()
        gaps=[]
        who=[]
        pts=[]
        for ix,i in enumerate(ids):
            model.pose(q[i],o[i],order)
            if not ix or dynamic:
                R=d.geom_xmat[room].reshape(-1,3,3)
                center=d.geom_xpos[room]+(R@m.geom_aabb[room,:3,None])[...,0]
                extent=(np.abs(R)@m.geom_aabb[room,3:,None])[...,0]
                lo,hi=center-extent,center+extent
                planes=m.geom_type[room]==mj.mjtGeom.mjGEOM_PLANE
            xyz=d.geom_xpos[active,None,:]
            outside=np.maximum(0.,np.maximum(lo-xyz,xyz-hi))
            near=(outside**2).sum(-1)<=(reach[:,None]+limit+1.e-7)**2
            pairs=np.nonzero(near|planes)
            distance,a,b=min(((mj.mj_geomDistance(m,d,int(active[u]),int(room[v]),limit,None),
                              int(active[u]),int(room[v])) for u,v in zip(*pairs)),
                             default=(limit,-1,-1))
            gaps.append(float(distance*1000))
            who.append((a,b))
            pts.append(d.xpos[m.geom_bodyid[active]])
        t=ts[ids]
        vals=np.array(gaps)
        j=int(np.argmin(vals))
        a,b=who[j]
        travel=0.
        pos=np.stack(pts)
        for i in range(1,len(ids)):
            if max(vals[i-1],vals[i])<2. and m.geom_bodyid[who[i][0]]==m.geom_bodyid[who[i-1][0]]:
                k=int(np.flatnonzero(active==who[i][0])[0])
                travel+=float(np.linalg.norm(pos[i,k]-pos[i-1,k]))*1e3
        return dict(samples=len(ids),first_s=float(t[0]),last_s=float(t[-1]),min_mm=float(vals[j]),
                    closest_s=float(t[j]) if vals[j]<limit*1000 else None,
                    near_2mm_s=float(np.sum(vals<2.)*.02),near_15mm_s=float(np.sum(vals<15.)*.02),
                    link_travel_near_2mm_mm=travel,capped_at_mm=50,
                    closest_link=m.body(m.geom_bodyid[a]).name if b>=0 and vals[j]<50 else None,
                    closest_node=label.get(m.geom(b).name,m.geom(b).name) if b>=0 and vals[j]<50 else None)
    return gaps


def runblock(args):
    task,labels,geometry=args
    root,refs,c,rows=task
    out=block(task) if geometry else [
           dict(job=root.name,clip=c["clip"],slot=r["slot"],env_id=r["env_id"],
                 variant=r["variant"],sha256=r["data_sha256"]) for r in rows]
    compare=video_space(refs,c)
    robot=RegisteredModel(refs,c)
    gap=table_probe(robot,c)
    entire=room_probe(robot,c)
    if not labels:
        # Early archives have all joint states but no direct link log.
        # Reconstruct the reported landmarks from those samples and mark
        # the origin of the measurement on every result.
        landmarks=[f"{s}_{k}_link" for s in ("left","right")
                   for k in ("wrist_yaw","elbow","knee")]
        ids=[robot.m.body(n).id for n in landmarks]
    for v,r in zip(out,rows):
        v["checkpoint"]=r["checkpoint"]
        p=root/"results"/r["data"]
        assert v["sha256"]==digest(p)
        with np.load(p,allow_pickle=False) as z:
            v["table_approach"]=gap(z,r["preclose_motion_time_s"])
            v["room_approach"]=entire(z,r["preclose_motion_time_s"])
            if labels:
                v["video"]=compare(z,labels,r["preclose_motion_time_s"])
                v["video"]["position_source"]="simulator_link_states"
            else:
                assert "native_link_position" not in z
                names=z["joint_names"].tolist()
                poses,o=z["qpos"],z["object_pose_wxyz"]
                idx=np.arange(0,len(poses),10)
                xyz=[]
                for j in idx:
                    robot.pose(poses[j],o[j],names,collisions=False)
                    xyz.append(robot.d.xpos[ids]@robot.R.T+robot.t)
                samples=dict(time=z["time"],native_link_index=idx,native_link_position=np.stack(xyz))
                v["video"]=compare(samples,landmarks,r["preclose_motion_time_s"])
                v["video"]["position_source"]="calibrated_fk_of_logged_joints"
    return out


def screen(jobs,output,workers,video_only):
    summary=dict(method=__doc__,jobs={},cases=[],complete=False,dense_geometry=not video_only)
    work=[]
    for root in jobs:
        results=root/"results"
        doc=json.loads((results/"report.json").read_text())
        if doc["study"].get("command_bank"):
            results,score,doc,refs,bank,path=load(root)
        else:
            score=json.loads((root/"audit/scores.json").read_text())
            assert score["complete"] and score["report_sha256"]==digest(results/"report.json")
            assert doc["protocol"]=="six_contact_trials_v1" and "command_bank_sha256" not in doc
            refs=Path(doc["reference_dir"])
            assert doc["manifest_sha256"]==digest(refs/"manifest.json")
            assert all(r["variant"]=="control" for r in score["rows"])
            bank=path=None
        assert (doc["complete"] and not doc["body_prescribed"] and not doc["artificial_support"]
            and doc["object_pose_writes_after_initialization"]==0 and not doc["disabled_colliders"])
        assert doc["physics_dt"]==.005 and doc["gravity"]==[0.,0.,-9.81]
        assert root.name not in summary["jobs"]
        summary["jobs"][root.name]=dict(report=digest(results/"report.json"),
                    audit=digest(root/"audit/scores.json"),bank=digest(path) if path else None)
        assert len(doc["cases"])==len(score["rows"])
        assert sorted(x["data_sha256"] for x in doc["cases"])==sorted(x["data_sha256"] for x in score["rows"])
        for c in json.loads((refs/"manifest.json").read_text())["clips"]:
            clip=c["clip"]
            rows=[r for r in score["rows"] if r["clip"]==clip]
            expected=["control"]*doc["copies_per_clip"]
            if bank is not None:
                expected,=[v["variants"] for v in bank["clips"] if v["clip"]==clip]
            assert len(rows)==len(expected)*len(doc["checkpoints"])
            assert {(r["checkpoint"],r["slot"]) for r in rows}=={
                (k,i) for k in doc["checkpoints"] for i in range(len(expected))}
            for r in rows:
                assert r["variant"]==expected[r["slot"]] and r["reference_sha256"]==c["reference_sha256"]
            work.append(((root,refs,c,rows),doc.get("native_link_names"),not video_only))
    output.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for piece in pool.map(runblock,work):
            summary["cases"].extend(piece)
            cleared=sum(v.get("geometry",{}).get("passed",False) for v in piece) if not video_only else "-"
            print(piece[0]["job"],piece[0]["clip"],"trials",len(piece),"geometry",cleared,flush=True)
            (output/"progress.json").write_text(json.dumps(summary,allow_nan=False))
    summary["complete"]=True
    (output/"screen.json").write_text(json.dumps(summary,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("jobs",nargs="+",type=Path)
    p.add_argument("--workers",type=int,required=True)
    p.add_argument("--video-only",action="store_true",help="Supplement a separately verified dense audit")
    screen(**vars(p.parse_args()))
