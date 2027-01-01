"""Freeze one measured arm and/or finger proposal before native re-validation.

Only joint references and the common sampling clock can change. No object/root trajectory from
the trial is copied into the plan. Desired fingers use the observed articulation
at reference timestamps and bounded physical joint angles. Actuators retain
the exact tested reference. The unqualified export includes a matched pair of
240 Hz geometry checks and synchronized render inputs for both motions.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
from .reference_diagnostics import RegisteredModel, digest
from .assemble_reference_context import validate_six_scene_references
from .stance_lock import audit


def resample(times, recorded, values):
    assert len(values) == len(recorded) and (np.diff(recorded) > 0.).all()
    assert times[0] >= recorded[0] and times[-1] <= recorded[-1]
    return np.stack([np.interp(times, recorded, x) for x in values.T],-1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--case-data",required=True)
    args=p.parse_args()
    probe=args.probe/"report.json"
    d=json.loads(probe.read_text())
    assert d["complete"] and d["articulation_kinematics_flushed_before_step"]
    assert not any(d.get(k) for k in ("diagnostic_body_feedback","diagnostic_finger_feedback",
        "prescribed_body_constraint_diagnostic","diagnostic_body_velocity_target"))
    case,=[v for v in d["cases"] if v["data"]==args.case_data]
    raw=args.probe/case["data"]
    assert digest(raw)==case["data_sha256"]
    slot=case["env_id"]//6
    clip=case["clip"]
    profile=case["profile"]
    assert profile["parameters"]==[0.]*8 and profile["playback_rate"]==1.
    assert not any(profile.get(k) for k in ("velocity_lead_s","diagnostic_preload_scale","finger_reference_advance_frames"))
    asset=Path(d["assets_path"])
    assert digest(asset)==d["assets_sha256"]
    bundle=json.loads(asset.read_text())
    refs=Path(bundle["reference_dir"])
    assert digest(refs/"manifest.json")==d["reference_manifest_sha256"]
    mf=copy.deepcopy(validate_six_scene_references(bundle))
    c=mf["clips"][case["env_id"]%6]
    assert c["clip"]==clip and c["reference_sha256"]==case["reference_sha256"]
    model=RegisteredModel(refs,c)
    t,old,O,names=model.load()
    original_t=t.copy()
    with np.load(refs/c["reference"]) as z:
        arrays=dict(z)
    settings=bundle["pickup_probe"]
    assert len(settings["profiles"])==32 and case["data"]==f"{clip}_profile{slot}_iteration0.npz"
    arm=next((x for x in settings.get("arm_reference_banks",[]) if x["clip"]==clip),None)
    finger=settings["profiles"][slot].get("finger_reference_variants",{}).get(clip)
    timing=settings.get("time_reference_bank")
    assert arm or finger or timing
    evidence=dict(method=__doc__,source_sha256=digest(probe),case=case["data"],raw_sha256=digest(raw),
                  source_reference_sha256=c["reference_sha256"],motor_variant=finger,arm_variant=None)
    if timing:
        from .contact_clock import change,motion_table
        assert not arm and not finger and timing == d["unmaterialized_time_reference_bank"]
        assert timing["clip"]==clip and timing["reference_sha256"]==c["reference_sha256"]
        assert digest(timing["path"])==timing["sha256"]
        design=timing["designs"][slot]
        arrays,mapping=change(arrays,design,np.array(timing["kd_over_kp_s"]))
        t=arrays["time"]
        with np.load(timing["path"]) as z:
            assert len(t)==z["lengths"][slot]
            np.testing.assert_array_equal(motion_table(arrays),z["data"][slot,:len(t)])
        def frame(i):
            return int(mapping[i])
        c.update(frames=len(t),last_timestamp_s=float(t[-1]),contact_interval=[frame(i) for i in c["contact_interval"]])
        release=c.get("contact_release_evidence",{})
        if "finger_opening_interval_frames" in release:
            release["finger_opening_interval_frames"]=[frame(i) for i in release["finger_opening_interval_frames"]]
        for key in ("neutral_return_frame","revision_start_frame"):
            if key in release:release[key]=frame(release[key])
        evidence["time_variant"]=dict(sha256=timing["sha256"],slot=slot,design=design,
              parent_duration_s=float(original_t[-1]),mapped_duration_s=float(t[-1]),source_video_clock_explicit=True)
    if arm:
        assert arm in d["unmaterialized_arm_reference_variants"]
        assert digest(arm["path"])==arm["sha256"] and arm["reference_sha256"]==c["reference_sha256"]
        with np.load(arm["path"]) as z:
            np.testing.assert_array_equal(z["joint_names"],names[:29])
            np.testing.assert_array_equal(z["time"],t)
            arrays["body_joint_positions"]=z["body"][slot]
        evidence["arm_variant"]=dict(sha256=arm["sha256"],slot=slot,design=arm["designs"][slot])
        if "waist_evidence" in arm:
            evidence["arm_variant"]["waist_evidence"]=arm["waist_evidence"]
    if finger:
        assert digest(finger["path"])==finger["sha256"]
        with np.load(finger["path"]) as z:
            np.testing.assert_array_equal(z["finger_joint_names"],names[29:])
            np.testing.assert_array_equal(z["time"],t)
            arrays["finger_joint_positions"]=z["finger_joint_positions"]
    with np.load(raw) as z:
        np.testing.assert_array_equal(z["joint_names"],names)
        T=z["time"]
        physical=resample(t,T,z["qpos"][:,36:])
        for key,control in [("body_joint_positions","body_target"),("finger_joint_positions","finger_controller_reference")]:
            reconstructed=resample(np.minimum(T,t[-1]),t,arrays[key])
            evidence[control+"_maximum_reproduction_error_rad"]=float(abs(reconstructed-z[control]).max())
            assert evidence[control+"_maximum_reproduction_error_rad"]<5.e-5
    lo,hi=np.array([model.m.joint(n).range for n in names[29:]]).T
    arrays["finger_physical_joint_positions"]=np.clip(physical,lo,hi)
    evidence["physical_limit_projection_rad"]=float(abs(arrays["finger_physical_joint_positions"]-physical).max())
    for key in ("finger_velocity_feedforward_rad","finger_loaded_motor_offset_fraction"):
        arrays.pop(key,None)
    for key in ("finger_motor_reference","retained_native_grasp","grasp_motion_targets","grasp_posture_lock","native_tracking_clearance"):
        if key in c:
            evidence["historical_"+key]=c.pop(key)
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    states=out/"states";states.mkdir()
    root=out/"references";root.mkdir()
    for v in mf["clips"]:
        path=root/v["reference"]
        if v["clip"]!=clip:
            path.symlink_to((refs/v["reference"]).resolve())
        else:
            np.savez(path,**arrays)
            v.update(reference_sha256=digest(path),native_reference_selection=evidence)
    mf.update(status="Reference selected for new native replay",training_started=False)
    (root/"manifest.json").write_text(json.dumps(mf,indent=2))
    bundle.pop("full_pickup_validation",None)
    bundle.update(reference_dir=str(root.resolve()),physics_validated=False,source_manifest_sha256=digest(root/"manifest.json"),
        pickup_probe=dict(record_env_ids=list(range(case["env_id"]%6,192,6)),
            profiles=[dict(label=f"fixed_{j}",parameters=[0.]*8,ramp=False,playback_rate=1.) for j in range(32)]))
    validate_six_scene_references(bundle)
    (out/"bundle.json").write_text(json.dumps(bundle,indent=2))
    cases=[];metrics={}
    for label,folder in [("parent",refs),("candidate",root)]:
        meta=json.loads((folder/"manifest.json").read_text())["clips"][case["env_id"]%6]
        world=RegisteredModel(folder,meta)
        stamps,q,obj,keys=world.load()
        np.testing.assert_array_equal(stamps,t if label=="candidate" else original_t)
        np.testing.assert_array_equal(obj,arrays["object_pose_wxyz"] if label=="candidate" else O)
        np.testing.assert_array_equal(q[:,:7],arrays["root_pose_wxyz"] if label=="candidate" else old[:,:7])
        assert keys==names
        path=states/f"{clip}_{label}.npz"
        np.savez(path,time=stamps,qpos=q,object_pose_wxyz=obj,joint_names=np.array(names))
        cases.append(dict(clip=clip,label=label,motion=int(clip[-2:]),data=path.name,data_sha256=digest(path),
            reference_dir=str(folder.resolve()),reference_manifest_sha256=digest(folder/"manifest.json"),
            kinematic_calibration=meta["kinematic_calibration"],termination=["Geometric comparison before native pickup validation"]))
        metrics[label]=audit(world,stamps,q,obj,names,True)
    (states/"report.json").write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2))
    (out/"report.json").write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,
         method=__doc__,clips=[dict(clip=clip,evidence=evidence,metrics=metrics)]),indent=2))
    print("PROPOSAL_FROZEN",clip,slot,flush=True)


if __name__=="__main__":
    main()
