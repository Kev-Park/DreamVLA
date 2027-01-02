"""Independent pickup event and contact-patch diagnostics at physics rate.

A lift event needs 200 ms of continuous hand load, center rise >1 cm, no
geometric support within 3 mm, and native non-robot upward force at most 10%
of weight. Count at any time, independent of task timing. This is supplementary
to, and cannot substitute for, the full carry, endpoint and collision checks.
The location test compares the deepest live point per link to the demonstrated
aggregate point for that link. The two point estimators are not identical.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest
from .contact_score import supports,load_episode


def longest(keep,dt):
    b=np.flatnonzero(np.diff(np.r_[0,keep,0].astype(int))).reshape(-1,2)
    return float((b[:,1]-b[:,0]).max(initial=0)*dt)


def evidence(z, c, names, proven, supported):
    times=z["time"].astype(float)
    dt=float(np.median(np.diff(times)))
    assert abs(dt-.005)<1.e-6
    o=z["object_pose_wxyz"]
    w=np.linalg.norm(z["object_hand_force"],axis=2)
    non_hand=z["object_environment_contact_force"][:,2]
    parts=[np.array([s.startswith(side+"_") for s in names]) for side in c["active_hands"]]
    hand=np.stack([w[:,a].sum(1)>.1 for a in parts])
    load=non_hand<=.1*c["mass_kg"]*9.81
    rise=o[:,2]-o[0,2]
    position=np.linalg.norm(o[:,:3]-o[0,:3],axis=1)
    angle=Rotation.from_quat(o[:,[4,5,6,3]])
    diff=np.degrees((angle[0].inv()*angle).magnitude())
    airborne=hand.all(0)&load&(rise>.01)
    if longest(airborne,dt)>=.01:
        airborne[airborne]&=~supported(o[airborne])
    else:
        airborne[:]=False
    evt=longest(airborne,dt)
    n=int(round(.2/dt))
    best=int(np.convolve(airborne.astype(int),np.ones(n,dtype=int),mode="valid").max(initial=0))
    goal=proven["target_object_pose"]
    t=proven["time"]
    ix=np.minimum(np.rint(times*30).astype(int),len(t)-1)
    active=(times<=t[-1])&proven["carry"][ix]
    need=proven["contact_mask"][:,[proven["body_names"].tolist().index(n) for n in names]]
    all_contact=np.all([need[:,a].any(1) for a in parts],axis=0)
    start=int(np.flatnonzero(proven["carry"])[0])
    begin=np.flatnonzero(np.convolve(all_contact.astype(int),np.ones(4,dtype=int),mode="valid")==4)
    hold=float(t[begin[(begin>=start-45)&(begin<=start+2)][0]])
    early=times<hold-.18
    def first(mask):
        return float(times[np.flatnonzero(mask)[0]]) if mask.any() else None
    # Resolve the patch in the *measured object* frame. The independent
    # reference still determines correct transport, including target timing.
    tip=z["contact_point"] if "contact_point" in z else z["object_robot_contact_position"][:,:len(names)]
    point=np.einsum("tij,tkj->tki",angle.inv().as_matrix(),tip-o[:,None,:3])
    target=proven["contact_position"][:,[proven["body_names"].tolist().index(n) for n in names]]
    common=(w>.1)&need[ix]&active[:,None]&np.isfinite(point).all(2)
    ed=np.linalg.norm(point-target[ix],axis=2)
    near=common&(ed<.025)
    denom=need[proven["carry"]].sum()/30
    near_on_all=np.all([near[:,a].any(1) for a in parts],axis=0)
    force=np.stack([w[:,a].sum(1) for a in parts])
    return dict(measured_onset_s=hold,first_any_contact_s=first(hand.any(0)),
             first_all_contact_s=first(hand.all(0)),first_shift_s=first(position>.008),
             first_tilt_s=first(diff>10.),first_unsupported_load_s=first(airborne),
             maximum_early_shift_mm=float(position[early].max(initial=0)*1000),
             maximum_early_tilt_deg=float(diff[early].max(initial=0)),
             first_lift_reference_s=float(t[start]),full_event=bool(evt>=.2-1.e-6),
             longest_event_s=evt,most_loaded_in_200_ms=best/n,
             mean_intended_link_recall=float(common.sum()*dt/max(.001,denom)),
             mean_patch_recall=float(near.sum()*dt/max(.001,denom)),
             all_required_patches_during_carry_s=float(near_on_all.sum()*dt),
             peak_force_N=force.max(1).astype(float).tolist(),
             max_rise_mm=float(rise.max()*1000),angle_at_max_rise_deg=float(diff[rise.argmax()]),
             position_at_end_mm=float(1000*np.linalg.norm(o[-1,:3]-goal[-1,:3])))


def run(records, bundle_path, jobs, out):
    bundle=json.loads(bundle_path.read_text())
    proof=Path(bundle["full_pickup_validation"]["path"])
    assert digest(proof)==bundle["full_pickup_validation"]["sha256"]
    prior=json.loads(proof.read_text())
    refs=Path(bundle["reference_dir"])
    manifest=refs/"manifest.json"
    rep=json.loads((records/"report.json").read_text())
    assert rep["complete"] and digest(manifest)==rep["manifest_sha256"]
    out.mkdir(exist_ok=False,parents=True)
    report=dict(scope=__doc__,complete=False,witness=[],trials=[],jobs={},
                proof_sha256=digest(proof),records_sha256=digest(records/"report.json"))
    for c in json.loads(manifest.read_text())["clips"]:
        clip=c["clip"]
        model=RegisteredModel(refs,c)
        t,q,obj,names=model.load()
        support=supports(model,names,q,obj)
        rr,=[s for s in rep["clips"] if s["clip"]==clip]
        pp=records/rr["record"]
        assert digest(pp)==rr["record_sha256"]
        with np.load(pp,allow_pickle=False) as x:
            proven=dict(x)
        pr,=[s for s in prior["clips"] if s["clip"]==clip]
        receipt=Path(pr["probe_report"]["path"])
        assert digest(receipt)==pr["probe_report"]["sha256"]
        path=receipt.parent/pr["case_data"]
        assert digest(path)==rr["input_sha256"]
        with np.load(path,allow_pickle=False) as z:
            v=evidence(z,c,json.loads(receipt.read_text())["contact_filter_bodies"],proven,support)
        report["witness"].append(dict(clip=clip,**v))
        for job in jobs:
            results=job/"results"
            doc=json.loads((results/"report.json").read_text())
            assert doc["complete"] and not doc["body_prescribed"]
            alt=Path(doc["reference_dir"])
            assert digest(alt/"manifest.json")==doc["manifest_sha256"]
            spec,=[x for x in json.loads((alt/"manifest.json").read_text())["clips"] if x["clip"]==clip]
            assert digest(alt/spec["reference"])==spec["reference_sha256"]
            if c["reference_sha256"]!=spec["reference_sha256"]:
                # A free-space approach change may use a parent contact record
                # only if the entire grasp and independent object stay fixed.
                load=int(np.flatnonzero(proven["carry"])[0])
                with np.load(alt/spec["reference"]) as x, np.load(refs/c["reference"]) as y:
                    for k in ("time","object_pose_wxyz","finger_joint_positions","root_pose_wxyz"):
                        np.testing.assert_array_equal(x[k],y[k])
                    np.testing.assert_array_equal(x["body_joint_positions"][int(c["contact_interval"][0]):],
                                                  y["body_joint_positions"][int(c["contact_interval"][0]):])
            report["jobs"][job.name]=digest(results/"report.json")
            for r in doc["cases"]:
                if r["clip"]!=clip:continue
                z=load_episode(results,r)
                v=evidence(z,c,doc["contact_filter_bodies"],proven,support)
                report["trials"].append(dict(job=job.name,clip=clip,slot=r["slot"],checkpoint=r["checkpoint"],
                     variant=r["variant"],case_sha256=r["data_sha256"],**v))
        print(clip,"witness",round(report["witness"][-1]["longest_event_s"],3),
              "policy",round(max(r["longest_event_s"] for r in report["trials"] if r["clip"]==clip),3),flush=True)
    report["complete"]=True
    (out/"events.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records",type=Path)
    parser.add_argument("bundle",type=Path)
    parser.add_argument("jobs",type=Path,nargs="+")
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    run(a.records,a.bundle,a.jobs,a.output)
