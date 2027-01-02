"""Score the first free-body episode of each scene/slot. No model updates.

Use the same support geometry, contact loads, depth and carry criteria as
audit_pickup_trial. The tracker terminates at the reference horizon, so its
terminal window is the final 0.4 s before timeout. There is no extra scripted
hold. Incomplete episodes cannot pass. Slots in a process share a simulator.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation,Slerp
from .reference_diagnostics import RegisteredModel,digest


def supports(model,names,Q,O):
    model.pose(Q[0],O[0],names,collisions=False)
    # Match the prescribed-body audit exactly (a floor or table within 3 mm).
    A=Rotation.from_quat(O[0,[4,5,6,3]]).as_matrix();vertices=[]
    for g in model.object_geoms:
     if model.m.geom_type[g]==mj.mjtGeom.mjGEOM_CYLINDER:
      angle=np.arange(128)*2*np.pi/128;radius,half=model.m.geom_size[g,:2]
      points=np.concatenate([np.c_[radius*np.cos(angle),radius*np.sin(angle),np.full(len(angle),z)] for z in [-half,half]])
      world=(points@model.d.geom_xmat[g].reshape(3,3).T+model.d.geom_xpos[g])@model.R.T+model.t
     else:world=model.vertices(g)
     vertices.append((world-O[0,:3])@A)
    local=np.concatenate(vertices)
    scene=json.loads((Path(model.scene).parent/'collision_scene_receipt.json').read_text());name=next(v['geom_name'] for v in scene['parametric_room_proxy_coverage'] if v['node']=='tabletop')
    points=model.vertices(model.m.geom(name).id);center=points.mean(0);U,S,V=np.linalg.svd(points-center,full_matrices=False);axes=V.T;normal=axes[:,2]
    if normal[2]<0:normal=-normal
    top=float((points@normal).max());bounds=[((points-center)@axes[:,:2]).min(0),((points-center)@axes[:,:2]).max(0)]
    def supported(poses):
     rotations=Rotation.from_quat(poses[:,[4,5,6,3]]).as_matrix();out=np.zeros(len(poses),dtype=bool)
     for start in range(0,len(poses),100):
      end=min(len(poses),start+100);v=np.einsum('tij,nj->tni',rotations[start:end],local)+poses[start:end,None,:3]
      floor=v[:,:,2].min(1)<=.003;xy=(v-center)@axes[:,:2];height=v@normal-top
      within=np.all((xy>=np.array(bounds[0])-.002)&(xy<=np.array(bounds[1])+.002),axis=-1)
      table=(within&(abs(height)<=.003)).any(1);out[start:end]=floor|table
     return out
    return supported


def interp(time, t, x):
    pos=np.stack([np.interp(time,t,x[:,j]) for j in range(3)],axis=1)
    quat=Slerp(t,Rotation.from_quat(x[:,[4,5,6,3]]))(time.clip(t[0],t[-1])).as_quat()[:,[3,0,1,2]]
    return np.c_[pos,quat]


def body(m, name):
    b=m.m.body(name).id
    return m.R@m.d.xpos[b]+m.t, m.R@m.d.xmat[b].reshape(3,3)


def hand_body(name, c):
    return any(name.startswith(s+"_hand_") or name in [s+"_wrist_yaw_link",s+"_rubber_hand"] for s in c["active_hands"])


def geometry(m,t,q,obj,names,c):
    worst,hand=None,None
    for i in range(len(t)):
        m.pose(q[i],obj[i],names)
        for hit in m.collisions():
            if hit["category"]=="object_room":continue
            if hit["category"]=="robot_room" and any("ankle" in x for x in hit["bodies"]):continue
            h=dict(time_s=float(t[i]),**hit)
            if hit["category"]=="object_robot" and any(hand_body(x,c) for x in hit["bodies"]):
                if hand is None or hand["depth_m"]<hit["depth_m"]:hand=h
            elif worst is None or worst["depth_m"]<hit["depth_m"]:worst=h
    return dict(unwanted=worst,hand=hand,passed=bool((not worst or worst["depth_m"]<.001) and
                (not hand or hand["depth_m"]<.003)),samples=len(t))


def load_episode(folder,r):
    path=folder/r["data"]
    assert path.name==r["data"] and digest(path)==r["data_sha256"]
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def measured_link_error(model,doc,z):
    if "native_link_index" not in z:
        return None
    lookup = {model.m.body(i).name:i for i in range(model.m.nbody)}
    pairs = [(k,lookup[s]) for k,s in enumerate(doc["native_link_names"]) if s in lookup]
    assert len(pairs)>=30
    src,dst = np.array(pairs).T
    delta = []
    names = z["joint_names"].tolist()
    for i,actual in zip(z["native_link_index"],z["native_link_position"]):
        model.pose(z["qpos"][i],z["object_pose_wxyz"][i],names,collisions=False)
        delta.append(np.linalg.norm(model.d.xpos[dst]@model.R.T+model.t-actual[src],axis=1))
    delta = np.array(delta)*1000
    i,j = np.unravel_index(delta.argmax(),delta.shape)
    return dict(maximum_mm=float(delta.max()),p95_mm=float(np.percentile(delta,95)),
                worst_time_s=float(z["time"][z["native_link_index"][i]]),
                worst_body=doc["native_link_names"][src[j]],matched=len(pairs),samples=len(delta))


def errors(m,names,t,q,obj,row,z,c):
    # Sample the same times with commanded FK, measured FK and the actual
    # object. Keep the independent source object in the desired frame.
    order=[z["joint_names"].tolist().index(n)+7 for n in names]
    out={}
    start=c["contact_interval"][0]
    for side in c["active_hands"]:
        residual=[]
        for k in range(max(0,start-9),min(len(t),start+4)):
            j=int(np.argmin(abs(z["time"]-t[k])))
            if abs(z["time"][j]-t[k])>.009:continue
            pts=[]
            for state,o in [(q[k],obj[k]),(np.r_[z["qpos"][j,:7],z["qpos"][j,order]],z["object_pose_wxyz"][j])]:
                m.pose(state,o,names,collisions=False)
                w,rot=body(m,side+"_wrist_yaw_link")
                s,_=body(m,side+"_shoulder_pitch_link")
                torso,axes=body(m,"torso_link")
                objaxes=Rotation.from_quat(o[[4,5,6,3]]).as_matrix()
                pts.append((w,s,axes.T@(w-s),objaxes.T@(w-o[:3]),rot))
            residual.append([*(pts[1][0]-pts[0][0]),*(pts[1][1]-pts[0][1]),
                             *(pts[1][2]-pts[0][2]),*(pts[1][3]-pts[0][3]),
                             Rotation.from_matrix(pts[1][4]@pts[0][4].T).magnitude()])
        if not residual:continue
        v=np.array(residual)
        out[side]={"wrist_world_mm":(v[:,:3].mean(0)*1000).tolist(),"shoulder_world_mm":(v[:,3:6].mean(0)*1000).tolist(),
                   "arm_local_mm":(v[:,6:9].mean(0)*1000).tolist(),"object_local_mm":(v[:,9:12].mean(0)*1000).tolist(),
                   "wrist_error_mm":float(np.linalg.norm(v[:,:3],axis=1).mean()*1000),
                   "orientation_deg":float(np.degrees(v[:,12]).mean())}
    return out


def evaluate(folder, doc, model, c, case, target):
    z=load_episode(folder,case)
    time=z["time"]
    t,q,obj,names,expected,carry,rest=target
    assert len(time)>1 and np.allclose(time,(np.arange(len(time))+1)*doc["physics_dt"])
    assert time[-1]<t[-1]+.025 and len(time)<=len(carry)
    poses=z["object_pose_wxyz"]
    intent=expected[:len(time)]
    support=z["object_environment_contact_force"][:,2]>.1*c["mass_kg"]*9.81
    hit=np.linalg.norm(z["object_hand_force"],axis=2)
    contact=np.ones(len(time),dtype=bool)
    digits={}
    mask=carry[:len(time)]
    total=int(carry.sum())
    for side in c["active_hands"]:
        cols=[j for j,n in enumerate(doc["contact_filter_bodies"]) if n.startswith(side+"_")]
        assert len(cols)==7
        contact &= hit[:,cols].sum(1)>.1
        digits[side]=[float(x) for x in (hit[mask][:,cols]>.1).sum(0)/total]
    def frac(x):return float(np.count_nonzero(x&mask)/total)
    error=np.linalg.norm(poses[:,:3]-intent[:,:3],axis=1)
    tail=time>=time[-1]-.4
    end=bool(support[tail].mean()>.9) if rest else bool(contact[tail].mean()>.8)
    loc=poses[tail,:3]
    vel=np.linalg.norm(np.diff(loc,axis=0),axis=1)/doc["physics_dt"]
    rot=Rotation.from_quat(poses[tail][:,[4,5,6,3]])
    ang=(rot[:-1].inv()*rot[1:]).magnitude()/doc["physics_dt"]
    stable=bool(len(vel)>=75 and vel.max()<.05 and ang.max()<.25 and np.linalg.norm(loc-loc[0],axis=1).max()<.01)
    complete=bool(case["termination"]==["time_out"] and abs(time[-1]-t[-1])<.025)
    depth=np.maximum(-z["native_contact_min_separation"],0.)
    grasp=np.array([hand_body(n,c) for n in doc["robot_contact_filter_bodies"]])
    hand=float(depth[:,grasp].max())
    other=float(depth[:,~grasp].max())
    native=bool(hand<.003 and other<.001)
    pass_task=bool(complete and frac(~support)>=.9 and frac(contact)>=.8 and frac(error<.05)>=.8
                   and error[-1]<.05 and end and stable)
    dense=None
    if (pass_task and native) or case["slot"]==0:
        dense=geometry(model,time,z["qpos"],poses,z["joint_names"].tolist(),c)
    start=c["contact_interval"][0]
    near=(time>t[start]-.4)&(time<t[start]+.50)
    contact_start=float(time[contact][0]) if contact.any() else None
    carry_hit=(~support)&contact&(error<.05)&mask
    bounds=np.flatnonzero(np.diff(np.r_[0,carry_hit,0].astype(int)))
    longest=float(np.diff(bounds.reshape(-1,2),axis=1).max(initial=0)*doc["physics_dt"])
    return dict(**case,task_pass=pass_task,native_pass=native,all_pass=bool(pass_task and native and dense and dense["passed"]),
                complete_episode=complete,carry_unsupported=frac(~support),carry_contact=frac(contact),
                carry_near=frac(error<.05),carry_joint=frac(carry_hit),longest_joint_s=longest,
                required_hands=list(c["active_hands"]),contact_start=contact_start,digit_contact=digits,
                grasp_window_contact=bool((contact&near).any()),end_supported_target=bool(rest),
                end_mechanism=end,end_stable=stable,end_error_m=float(error[-1]),
                maximum_hand_depth_mm=1000*hand,maximum_other_depth_mm=1000*other,
                lift_m=float((poses[:,2]-obj[0,2]).max()),reference_lift_m=float(np.ptp(obj[:,2])),
                dense=dense,native_to_replay=measured_link_error(model,doc,z),
                preclose=errors(model,names,t,q,obj,case,z,c),
                preclose_motion_time_s=float(t[start]),carry_samples=total)

def analyze(folder,contacts=None):
    doc=json.loads((folder/"report.json").read_text())
    assert doc["complete"] and doc["protocol"]=="six_contact_trials_v1" and not doc["body_prescribed"]
    refs=Path(doc["reference_dir"])
    assert digest(refs/"manifest.json")==doc["manifest_sha256"]
    result={"complete":False,"protocol":"free_body_same_task_v1","report_sha256":digest(folder/"report.json"),
            "reference_dir":str(refs),"study":doc["study"],"rows":[],"summary":[],
            "criteria":__doc__,"unit":"Shared-simulator slots, descriptive repeats, no independence assumption."}
    for c in json.loads((refs/"manifest.json").read_text())["clips"]:
        model=RegisteredModel(refs,c)
        t,q,obj,names=model.load()
        if contacts is not None:
            from .grip_clock import measured_grip
            timing=measured_grip(contacts,doc["manifest_sha256"],c,t,obj)
            result.setdefault("measured_grip",{})[c["clip"]]=timing
            c=dict(c,contact_interval=[timing["closure_frame"],c["contact_interval"][1]])
        n=int(np.ceil((t[-1]+.025)/doc["physics_dt"]))
        ti=(np.arange(n)+1)*doc["physics_dt"]
        expected=interp(ti,t,obj)
        s=supports(model,names,q,obj)(expected)
        carry=((expected[:,2]-obj[0,2])>.01)&~s&(ti<=t[-1])
        assert carry.any()
        target=(t,q,obj,names,expected,carry,s[-1])
        rows=[]
        for case in doc["cases"]:
            if case["clip"]!=c["clip"]:continue
            assert case["reference_sha256"]==c["reference_sha256"]
            rows.append(evaluate(folder, doc, model, c, case, target))
        result["rows"].extend(rows)
        for ck,variant in sorted({(r["checkpoint"],r["variant"]) for r in rows}):
            v=[r for r in rows if r["checkpoint"]==ck and r["variant"]==variant]
            out=dict(clip=c["clip"],checkpoint=ck,variant=variant,n=len(v))
            out.update({name:sum(int(r[name]) for r in v) for name in ("complete_episode","grasp_window_contact","task_pass","native_pass","all_pass")})
            out.update({name:float(np.mean([r[name] for r in v])) for name in ("carry_contact","carry_joint","carry_unsupported","carry_near","lift_m","longest_joint_s")})
            out["preclose"]={}
            for side in c["active_hands"]:
                group=[r["preclose"][side] for r in v if side in r["preclose"]]
                if group:
                    out["preclose"][side]={k:np.mean([r[k] for r in group],axis=0).tolist() for k in group[0]}
            result["summary"].append(out)
            print(c["clip"],ck,variant,"n",len(v),"window",out["grasp_window_contact"],
                  "task",out["task_pass"],"all",out["all_pass"],"contact",round(out["carry_contact"],3),
                  "wrist mm",[round(s["wrist_error_mm"]) for s in out["preclose"].values()],flush=True)
    assert len(result["rows"])==len(doc["cases"])
    result["complete"]=True
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--contacts",type=Path)
    a=p.parse_args()
    a.output.mkdir(exist_ok=False,parents=True)
    (a.output/"scores.json").write_text(json.dumps(analyze(a.folder,a.contacts),indent=2,allow_nan=False))
