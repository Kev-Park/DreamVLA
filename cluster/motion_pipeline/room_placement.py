"""Propose a coherent stance change only after repeated non-arm room contacts.

Use measured collision normals in the registered scene. A single bounded
horizontal shift moves the root and both feet together. Project the active
arm back to the original world wrist poses during the approach and hold.
The floor, all static geometry, camera, object, fingers and timing stay fixed.
Every exported proposal is unqualified until independent native verification.
"""
import argparse
import copy
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation

from .assemble_reference_context import validate_six_scene_references
from .contact_score import load_episode,hand_body
from .grip_clock import measured_grip
from .paired_refinement import fade
from .reference_diagnostics import RegisteredModel,digest
from .repair_reference_support import wrists
from .smooth_loaded_arm_branches import project_smooth_arms,dense_wrist_errors
from .stance_lock import audit


def evidence(m,c,names,manifest,history,start):
    observations=[]
    directions=[]
    for root,variant in history:
        report=root/"results/report.json"
        doc=json.loads(report.read_text())
        check=json.loads((root/"audit/scores.json").read_text())
        assert doc["complete"] and doc["manifest_sha256"]==manifest
        assert check["complete"] and check["report_sha256"]==digest(report)
        b=doc["study"]["command_bank"]
        assert digest(b["path"])==b["sha256"]
        plan=json.loads(Path(b["path"]).read_text())
        assert not plan.get("coupled")
        clip,=[s for s in plan["clips"] if s["clip"]==c["clip"]]
        raw=Path(b["path"]).parent/clip["file"]
        assert digest(raw)==clip["sha256"]
        with np.load(raw) as a:
            delta=a["delta"]
        for case in check["rows"]:
            if case["clip"]!=c["clip"] or case["variant"]!=variant:
                continue
            change=delta[case["slot"]]
            locked=[k for k,n in enumerate(names[:29]) if not any(t in n for t in ("shoulder","elbow","wrist"))]
            assert not change[:,locked].any() and change.any()
            z=load_episode(root/"results",case)
            order=[z["joint_names"].tolist().index(k)+7 for k in names]
            worst=None
            for i in range(0,len(z["time"]),4):
                if z["time"][i]>start:
                    break
                a=z["qpos"][i]
                m.pose(np.r_[a[:7],a[order]],z["object_pose_wxyz"][i],names)
                for h in m.d.contact:
                    if h.dist>=-.001:
                        continue
                    g,j=h.geom
                    if sorted([m.kinds[g],m.kinds[j]])!=["robot","room"]:
                        continue
                    rb=g if m.kinds[g]=="robot" else j
                    wall=j if rb==g else g
                    link=m.m.body(m.m.geom_bodyid[rb]).name
                    if not any(n in link for n in ("hip","pelvis","knee","waist")):
                        continue
                    direction=m.R@h.frame[:3]*(1. if wall==g else -1.)
                    direction[2]=0.
                    if np.linalg.norm(direction)<.5:
                        continue
                    if worst is None or -h.dist>worst["depth_m"]:
                        worst=dict(body=link,room_shape=m.m.geom(int(wall)).name,
                           depth_m=float(-h.dist),time_s=float(z["time"][i]),
                           horizontal_normal=(direction/np.linalg.norm(direction)).tolist())
            observations.append(dict(study=str(root),variant=variant,slot=case["slot"],
                 case_sha256=case["data_sha256"],report_sha256=digest(report),contact=worst))
            if worst:
                directions.append(worst["horizontal_normal"])
    if len({x["study"] for x in observations if x["contact"]})<2:
        raise ValueError("Two qualified arm attempts with a measured body conflict are required")
    axis=np.median(directions,axis=0)
    assert np.linalg.norm(axis)>.8
    axis=axis/np.linalg.norm(axis)
    return axis,observations


def candidate(m,c,names,t,q,obj,goals,shift,onset,waist):
    X=q.copy()
    X[:,:3]+=shift
    # Unclosed fingers can first cross the object well before the measured
    # load. Return to the demonstrated approach before that swept region.
    end=onset-.9
    for k in np.flatnonzero(t<end):
        m.pose(X[k],obj[k],names)
        if any(hit["category"] in ("object_robot","robot_room") and
               any(hand_body(s,c) for s in hit["bodies"]) for hit in m.collisions()):
            end=min(end,t[k]-.25)
            break
    end=max(.4,end)
    begin=max(.1,end-1.4)
    arrival=fade((t-begin)/(end-begin))
    adapted={s:[(p+(1.-arrival[i])*(m.R.T@shift),A) for i,(p,A) in enumerate(goals[s])]
             for s in c["active_hands"]}
    first=int(np.flatnonzero(arrival>0)[0])
    X,_,columns=project_smooth_arms(m,t,X,obj,names,adapted,first,source_width=.4,include_waist=waist,
                                     free_end=True,waist_width=.13)
    # Preserve the opposite wrist relative to the translating pelvis even
    # when waist rotation is needed to reach. Without this projection the
    # opposite thumb can be swept through the hip by a small torso change.
    passive={s:[(p+m.R.T@shift,A) for p,A in pairs] for s,pairs in goals.items()
             if s not in c["active_hands"]}
    if waist and passive:
        X,_,opposite=project_smooth_arms(m,t,X,obj,names,passive,first,source_width=.3,
                                         free_end=True,arm_sides=list(passive))
        columns=np.r_[columns,opposite]
    immutable=[k for k in range(3,X.shape[1]) if k not in columns]
    np.testing.assert_array_equal(X[:,immutable],q[:,immutable])
    np.testing.assert_allclose(X[:,:3]-q[:,:3],np.broadcast_to(shift,X[:,:3].shape),atol=1e-10)
    depth=hand=pos=ang=0.
    conflict={}
    for i,row in enumerate(X):
        m.pose(row,obj[i],names)
        for side,target in adapted.items():
            link=m.m.body(side+"_wrist_yaw_link").id
            pt,A=target[i]
            if t[i]>=onset-.75:
                pos=max(pos,float(np.linalg.norm(m.d.xpos[link]-pt)))
                ang=max(ang,float(Rotation.from_matrix(A@m.d.xmat[link].reshape(3,3).T).magnitude()))
        for h in m.collisions():
            if h["category"]=="object_room" or (h["category"]=="robot_room" and any("ankle" in s for s in h["bodies"])):
                continue
            if h["category"]=="object_robot" and any(hand_body(s,c) for s in h["bodies"]):
                hand=max(hand,h["depth_m"])
                kind="hand"
            else:
                depth=max(depth,h["depth_m"])
                kind="unwanted"
            if kind not in conflict or conflict[kind]["depth_m"]<h["depth_m"]:
                conflict[kind]=dict(**h,time_s=float(t[i]))
    dense=dense_wrist_errors(m,t,X,obj,names,adapted,int(np.searchsorted(t,onset-.6)),len(t)-1)
    dv=float(abs(np.diff(X[:,columns],n=2,axis=0)).max()*900.)
    dd=float(np.max(abs(X[:,columns]-q[:,columns])))
    return X,dict(shift_m=shift.tolist(),waist=waist,wrist_m=pos,wrist_rad=ang,
           max_unwanted_m=depth,max_hand_m=hand,peak_acceleration=dv,peak_delta_rad=dd,
           dense_wrist=dense,conflict=conflict,arrival_window_s=[float(begin),float(end)],
           screen=bool(pos<.00035 and ang<.002 and depth<.001 and hand<.003))

def run(assets,records,output,name,history):
    bundle=json.loads(assets.read_text())
    refs=Path(bundle["reference_dir"])
    doc=copy.deepcopy(validate_six_scene_references(bundle))
    parent=refs/"manifest.json"
    manifest=digest(parent)
    c,=[x for x in doc["clips"] if x["clip"]==name]
    m=RegisteredModel(refs,copy.deepcopy(c))
    t,q,obj,names=m.load()
    timing=measured_grip(records,manifest,c,t,obj)
    onset=t[timing["closure_frame"]]
    direction,failures=evidence(m,c,names,manifest,history,onset)
    goals=wrists(m,q,obj,names)
    depth=np.median([s["contact"]["depth_m"] for s in failures if s["contact"]])
    target=min(.05,float(depth+.012))
    result=dict(complete=False,accepted=False,training_gate_passed=False,method=__doc__,
          source_bundle_sha256=digest(assets),parent_manifest_sha256=manifest,history=failures,
          target_shift_m=target,direction=direction.tolist(),trials=[],clips=[],
          revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    output.mkdir(parents=True,exist_ok=False)
    selected=None
    tangent=np.cross([0.,0.,1.],direction)
    if tangent@(obj[timing["closure_frame"],:3]-q[timing["closure_frame"],:3])<0:
        tangent=-tangent
    # Try a short component toward the object along the obstacle, which
    # can recover reach at an otherwise nearly straight elbow.
    tests=[(target*r,s) for r in [1.,.8,.6,.4] for s in [0.,.015,.03]]
    for step,slide in tests:
        shift=direction*step+tangent*slide
        if np.linalg.norm(shift)>.05:
            continue
        for waist in [False,True]:
            X,info=candidate(m,c,names,t,q,obj,goals,shift,onset,waist)
            result["trials"].append(info)
            (output/"progress.json").write_text(json.dumps(result,indent=2,allow_nan=False))
            print(name,np.round(shift,4),waist,{k:round(info[k],6) for k in
                     ("wrist_m","wrist_rad","max_unwanted_m","max_hand_m","peak_acceleration")},flush=True)
            if info["screen"] and info["peak_acceleration"]<=1.25*max(80.,float(abs(np.diff(q[:,7:36],n=2,axis=0)).max()*900.)):
                selected=(shift,X,info)
                break
        if selected is not None:
            break
    if selected is None:
        result.update(complete=True,exported=False,reason="No shift preserved the world-frame grasp and clearance")
        (output/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        return
    shift,X,info=selected
    outrefs=output/"references"
    states=output/"states"
    outrefs.mkdir()
    states.mkdir()
    meta=dict(method=__doc__,root_translation_world_m=shift.tolist(),source_reference_sha256=c["reference_sha256"],
              root_height_legs_and_clock_unchanged=True,required_hands=c["active_hands"],
              arm_attempts=failures,measured_timing=timing,selection=info,unqualified=True)
    for item in doc["clips"]:
        src=refs/item["reference"]
        dst=outrefs/item["reference"]
        if item["clip"]!=name:
            dst.symlink_to(src.resolve())
            continue
        with np.load(src) as f:
            data=dict(f)
        data.update(root_pose_wxyz=X[:,:7],body_joint_positions=X[:,7:36])
        np.savez(dst,**data)
        for key in ("native_tracking_clearance","grasp_motion_targets","local_repair_dofs"):
            if key in item:
                meta["superseded_"+key]=item.pop(key)
        item.update(reference_sha256=digest(dst),
             root_initial_displacement_world_m=(np.array(item.get("root_initial_displacement_world_m",[0.,0.,0.]))+shift).tolist(),
             root_placement_history=[*item.get("root_placement_history",[]),meta])
    doc.update(status="Unqualified placement diagnostic",training_started=False,
                placement_parent_sha256=manifest)
    (outrefs/"manifest.json").write_text(json.dumps(doc,indent=2,allow_nan=False))
    bundle.pop("full_pickup_validation",None)
    bundle.update(reference_dir=str(outrefs.resolve()),source_manifest_sha256=digest(outrefs/"manifest.json"),
                 physics_validated=False,pickup_probe=dict(record_env_ids=[i for i in range(192)
                 if doc["clips"][i%6]["clip"]==name],profiles=[dict(label=f"placement_{i}",
                 parameters=[0.]*8,ramp=False,playback_rate=1.) for i in range(32)]))
    validate_six_scene_references(bundle)
    (output/"bundle.json").write_text(json.dumps(bundle,indent=2,allow_nan=False))
    metrics={}
    cases=[]
    for key,pose,source in [("parent",q,refs),("candidate",X,outrefs)]:
        metrics[key]=dict(full_motion=audit(m,t,pose,obj,names,True),
            displacement_m=[0.,0.,0.] if key=="parent" else shift.tolist(),
            peak_body_velocity_rad_s=float(abs(np.diff(pose[:,7:36],axis=0)).max()*30),
            peak_body_acceleration_rad_s2=float(abs(np.diff(pose[:,7:36],axis=0,n=2)).max()*900))
        st=states/(name+"_"+key+".npz")
        np.savez(st,time=t,qpos=pose,object_pose_wxyz=obj,joint_names=np.array(names))
        cases.append(dict(clip=name,label=key,motion=int(name[-2:]),data=st.name,data_sha256=digest(st),
                     reference_dir=str(source.resolve()),reference_manifest_sha256=digest(source/"manifest.json"),
                     kinematic_calibration=c["kinematic_calibration"],contact_review_s=float(onset),
                     review_note="Unqualified placement geometry",termination=["Kinematic replay only"]))
    (states/"report.json").write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2))
    result.update(complete=True,exported=True,selected=info,clips=[dict(clip=name,metrics=metrics)])
    (output/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("PLACEMENT_READY",name,shift.tolist(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ["assets","records","output"]:
        p.add_argument(key,type=Path)
    p.add_argument("clip")
    p.add_argument("--history",nargs=2,action="append",required=True)
    a=p.parse_args()
    run(a.assets,a.records,a.output,a.clip,[(Path(f),v) for f,v in a.history])
