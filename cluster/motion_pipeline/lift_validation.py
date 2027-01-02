"""Independently audit lifted objects and full-motion geometry.

Keep the original task and stability criteria. An additional breakdown
isolates transport from final settling, and distinguishes low clearances
from genuinely unsupported lifts. Do not trim to a retrospectively selected
window. Check every physics sample in any episode with a sustained lift or
a reported task pass. A missing check is never a pass.
"""
from pathlib import Path
import argparse
import json

import numpy as np
from scipy.spatial.transform import Rotation

from .contact_score import geometry,load_episode,supports,interp
from .reference_diagnostics import RegisteredModel,digest


def population(file):
    from pxr import Usd,UsdPhysics
    stage=Usd.Stage.Open(str(file))
    links={}
    for p in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            links[str(p.GetName())]=[]
        if not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        owner=p
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner=owner.GetParent()
        if not owner or not UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get():
            continue
        links[str(owner.GetName())].append(dict(path=str(p.GetPath()),kind=str(p.GetTypeName()),
                                  approximation=str(p.GetAttribute("physics:approximation").Get())))
    return dict(path=str(file),sha256=digest(file),links=links,missing=[s for s,v in links.items() if not v])


def tail(t,o):
    keep=t>=t[-1]-.400001
    x=o[keep,:3]
    R=Rotation.from_quat(o[keep][:,[4,5,6,3]])
    dt=np.diff(t[keep])
    return dict(peak_m_s=float(np.max(np.linalg.norm(np.diff(x,axis=0),axis=1)/dt)),
                peak_rad_s=float(np.max((R[:-1].inv()*R[1:]).magnitude()/dt)),
                drift_m=float(np.linalg.norm(x-x[0],axis=1).max()))


def measure(z,row,names,clip,t,obj,support):
    time=z["time"]
    o=z["object_pose_wxyz"]
    desired=interp(time,t,obj)
    mask=(desired[:,2]-obj[0,2]>.01)&~support(desired)&(time<=t[-1])
    actual=(o[:,2]-o[0,2]>.01)&~support(o)
    load=z["object_environment_contact_force"][:,2]<=.1*clip["mass_kg"]*9.81
    forces=np.linalg.norm(z["object_hand_force"],axis=2)
    for side in clip["active_hands"]:
        cols=[i for i,b in enumerate(names) if b.startswith(side+"_")]
        load &= forces[:,cols].sum(1)>.1
    error=np.linalg.norm(o[:,:3]-desired[:,:3],axis=1)
    tilt=lambda p:Rotation.from_quat(p[:,[4,5,6,3]]).as_matrix()[:,:,2]
    angle=np.degrees(np.arccos(np.clip((tilt(o)*tilt(desired)).sum(1),-1.,1.)))
    reached=mask&actual&load
    gap=angle[reached]
    clocks=(time>=time[-1]-.4)
    total=max(1,row["carry_samples"])
    pre=bool(row["complete_episode"] and row["carry_unsupported"]>=.9 and row["carry_contact"]>=.8
           and row["carry_near"]>=.8 and row["end_error_m"]<.05 and row["end_mechanism"])
    assert bool(pre and row["end_stable"])==row["task_pass"]
    return dict(transport_before_stability=pre,stable=row["end_stable"],
          clear_contact_fraction=float(reached.sum()/total),
          clear_contact_on_path_fraction=float((reached&(error<.05)).sum()/total),
          axis_error_on_lift_median_deg=float(np.median(gap)) if len(gap) else None,
          axis_error_on_lift_p95_deg=float(np.percentile(gap,95)) if len(gap) else None,
          final_axis_error_deg=float(angle[-1]),final_error_m=float(error[-1]),
          peak_object_rise_m=float(o[:,2].max()-o[0,2]),
          reference_rise_m=float(obj[:,2].max()-obj[0,2]),tail=tail(time,o),
          end_clear_contact=float((actual&load)[clocks].mean()))


def audit(assets,history,output,robot):
    doc=json.loads(assets.read_text())
    refs=Path(doc["reference_dir"])
    manifest=refs/"manifest.json"
    proof=doc["full_pickup_validation"]
    assert digest(proof["path"])==proof["sha256"]
    checks=json.loads(Path(proof["path"]).read_text())
    data=[]
    for job,events in history:
        report=job/"results/report.json"
        result=json.loads(report.read_text())
        scores=json.loads((job/"audit/scores.json").read_text())
        study=json.loads(events.read_text())
        assert study["jobs"][job.name]==scores["report_sha256"]==digest(report)
        assert result["manifest_sha256"]==digest(manifest)
        assert result["complete"] and study["complete"] and scores["complete"]
        data.append((job,result,scores,{e["case_sha256"]:e for e in study["trials"] if e["job"]==job.name}))
    summary=dict(complete=False,method=__doc__,proof=proof,reference_sha256=digest(manifest),
        calibration=population(robot),clips=[],cases=[],jobs={p.name:dict(events_sha256=digest(f),
              report=digest(p/"results/report.json"),audit=digest(p/"audit/scores.json")) for p,f in history})
    output.mkdir(parents=True,exist_ok=False)
    for c in json.loads(manifest.read_text())["clips"]:
        clip=c["clip"]
        m=RegisteredModel(refs,c)
        t,q,obj,joints=m.load()
        support=supports(m,joints,q,obj)
        r,=[x for x in checks["clips"] if x["clip"]==clip]
        receipt=Path(r["probe_report"]["path"])
        assert digest(receipt)==r["probe_report"]["sha256"]
        with np.load(receipt.parent/r["case_data"]) as z:
            ti=z["time"]
            oi=z["object_pose_wxyz"]
            ix=ti<=t[-1]+1e-6
            summary["clips"].append(dict(clip=clip,target=tail(t,obj),witness_at_timeout=tail(ti[ix],oi[ix]),
                 witness_at_rest=tail(ti,oi),extra_s=float(ti[-1]-t[-1])))
        for job,rep,scores,events in data:
            assert set(rep["native_link_names"])==set(summary["calibration"]["links"])
            entries=[]
            for row in scores["rows"]:
                if row["clip"]!=clip:
                    continue
                evt=events[row["data_sha256"]]
                if not (evt["full_event"] or row["task_pass"]):
                    continue
                z=load_episode(job/"results",row)
                v=measure(z,row,rep["contact_filter_bodies"],c,t,obj,support)
                g=row["dense"] or geometry(m,z["time"],z["qpos"],z["object_pose_wxyz"],z["joint_names"].tolist(),c)
                entries.append(dict(job=job.name,clip=clip,variant=row["variant"],slot=row["slot"],
                    checkpoint=row["checkpoint"],sha256=row["data_sha256"],geometry=g,
                    native=row["native_pass"],task=row["task_pass"],all_pass=row["all_pass"],
                    duration_s=evt["longest_event_s"],**v))
            summary["cases"].extend(entries)
            print(job.name,clip,len(entries),"transport",sum(s["transport_before_stability"] for s in entries),
                  "geometry",sum(s["geometry"]["passed"] for s in entries),flush=True)
            (output/"progress.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    summary["complete"]=True
    (output/"clearance.json").write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets",type=Path)
    p.add_argument("robot",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--history",nargs=2,type=Path,action="append",required=True)
    a=p.parse_args()
    audit(a.assets,a.history,a.output,a.robot)
