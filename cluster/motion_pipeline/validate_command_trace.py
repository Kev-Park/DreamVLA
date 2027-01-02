"""Read-only audit of arm, digit and feedback commands recorded in an evaluation."""
import argparse
import json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest,RegisteredModel
from .contact_score import load_episode,body


def validate(root,output):
    data=root/"results"
    doc=json.loads((data/"report.json").read_text())
    cmd=doc["study"]["command_bank"]
    b=Path(cmd["path"])
    assert cmd["sha256"]==digest(b)
    bank=json.loads(b.read_text())
    placed=any("initial_xy_m" in x for x in bank["clips"])
    assert placed==("initial_placement" in doc)
    if placed:
        from .placement_table import offsets
        initial=offsets(bank,doc["copies_per_clip"])
    planted=any("starting_stance" in x for x in bank["clips"])
    assert planted==("initial_stance" in doc)
    if planted:
        from .placement_table import stance_table
        stance=stance_table(bank,b.parent,doc["copies_per_clip"])
        assert doc["initial_stance"]["verified"] and not placed
    refs=Path(doc["reference_dir"])
    assert digest(refs/"manifest.json")==doc["manifest_sha256"]==bank["manifest_sha256"]
    result=dict(complete=False,report_sha256=digest(data/"report.json"),command_sha256=digest(b),
                entries=[],motors_sha256={},servo=doc.get("servo"))
    assert doc["complete"] and doc["physics_dt"]==.005 and doc["control_dt"]==.02
    for c in json.loads((refs/"manifest.json").read_text())["clips"]:
        name=c["clip"]
        spec,=[s for s in bank["clips"] if s["clip"]==name]
        src=b.parent/spec["file"]
        assert digest(src)==spec["sha256"]
        result["motors_sha256"][name]=spec["sha256"]
        m=RegisteredModel(refs,c)
        t,q,obj,names=m.load()
        with np.load(refs/c["reference"]) as z:
            motor=z["finger_joint_positions"]
        with np.load(src) as f:
            cmds=dict(f)
        first=4 if bank.get("ramp_approach") else 31
        assert cmds["delta"].shape[1:]==(len(t),29)
        if not planted:
            assert not cmds["delta"][:, :first, :].any()
        assert not cmds["motor"][:, :31, :].any()
        for row in doc["cases"]:
            if row["clip"]!=name:
                continue
            i=row["slot"]
            v=spec["variants"][i]
            assert row["variant"]==v
            z=load_episode(data,row)
            raw=z["finger_motor_input"]
            ti=np.arange(len(raw))*.02
            expected=np.stack([np.interp(ti,t,col) for col in (motor+cmds["motor"][i]).T],axis=1)
            delta=float(abs(expected-raw).max())
            assert delta<1.e-4 and len(raw)*4==len(z["time"])
            if v=="control":
                assert not cmds["delta"][i].any() and not cmds["motor"][i].any()
            rec=dict(clip=name,slot=i,variant=v,episode_sha256=row["data_sha256"],steps=len(raw),
                     max_finger_input_error_rad=delta)
            immediate=[]
            if planted:
                sample=doc["initial_stance"]["cases"][name][i]
                offset=stance["first_two_frames"][row["motion"]-1][i][0]
                assert sample["env_id"]==row["env_id"]
                np.testing.assert_allclose(sample["robot"],q[0,:3]+offset[:3],atol=1e-5,rtol=0)
                np.testing.assert_allclose(sample["body"],q[0,7:36]+cmds["delta"][i,0],atol=2e-5,rtol=0)
                np.testing.assert_allclose(sample["object"],obj[0,:3],atol=1e-5,rtol=0)
                rec["initial_shift_m"]=float(np.linalg.norm(offset[:3]))
                if v in spec["starting_stance"]:
                    immediate=[names.index(n) for n in stance["joints"]]
            if placed:
                start=doc["initial_placement"]["cases"][name][i]
                xy=initial[row["motion"]-1,i]
                np.testing.assert_array_equal(start["translation_xy_m"],xy)
                np.testing.assert_allclose(start["initial_robot_m"],q[0,:3]+np.r_[xy,0.],atol=1.e-5)
                np.testing.assert_allclose(start["initial_object_m"],obj[0,:3],atol=1.e-5)
                assert row["env_id"]==start["env_id"]
                rec.update(translation_xy_m=xy.tolist(),initial_robot_m=start["initial_robot_m"],
                           initial_object_m=start["initial_object_m"])
            if "command_clock" in doc:
                trace=z["command_clock_after_step"][:-1]
                # After-step logs include one auto-reset at termination.
                actual=np.arange(1,len(raw))*.02
                np.testing.assert_allclose(trace[:,0],actual,atol=5.e-6)
                if v in spec.get("settle_time_s",{}):
                    warped=spec["settle_time_s"][v]
                    query=np.interp(actual,t,warped)
                    look=np.interp(actual+.9,t,warped)
                    np.testing.assert_allclose(trace[:,1],query,atol=1.e-5)
                    np.testing.assert_allclose(trace[:,2],look,atol=1.e-5)
                else:
                    query=actual
                    np.testing.assert_allclose(trace[:,1],query,atol=5.e-6)
                cur=np.stack([np.interp(query,t,col) for col in q[:,7:36].T],axis=1)
                impulse=np.stack([np.interp(query,t,col) for col in cmds["delta"][i].T],axis=1)
                if bank.get("ramp_approach"):
                    u=(actual/.28).clip(0.,1.)
                    ramp=np.broadcast_to((u*u*(3.-2.*u))[:,None],impulse.shape).copy()
                    ramp[:,immediate]=1.
                    impulse*=ramp
                err=float(np.max(abs(trace[:,3:]-cur-impulse)))
                assert err<1.e-4,(name,i,v,err)
                rec.update(max_base_command_error_rad=err,max_shift_s=float(abs(query-actual).max()))
            if "online" in bank:
                # Exclude only the auto-reset row in the command clock. The
                # separate physical score includes the terminal substep.
                log=z["servo_after_step"][:-1]
                assert log.shape==(len(raw)-1,2,19) and np.isfinite(log).all()
                dx,dr=log[:,:,6:9],log[:,:,9:12]
                active=cmds["active_hand"]
                def peak(x):
                    return float(np.linalg.norm(x,axis=-1).max())
                def increment(x):
                    return peak(np.diff(x,axis=0,prepend=np.zeros_like(x[:1])))
                rec.update(increment_m=increment(dx),increment_rad=increment(dr),
                           offset_m=peak(dx),offset_rad=peak(dr),arm_rad=float(abs(log[:,:,12:]).max()))
                assert rec["increment_m"]<=.005001 and rec["increment_rad"]<=.021001
                assert rec["offset_m"]<=.151 and rec["offset_rad"]<=.421 and rec["arm_rad"]<=.40001
                assert not dx[:,~active].any() and not dr[:,~active].any()
                if v in ("control","incumbent"):
                    assert not dx.any() and not dr.any()
                if v=="control":
                    assert not log[:,:,12:].any()
                order=[z["joint_names"].tolist().index(n)+7 for n in names]
                deviations=[]
                for step in np.unique(np.linspace(0,len(log)-1,9,dtype=int)):
                    j=4*step+3
                    a=z["qpos"][j]
                    m.pose(np.r_[a[:7],a[order]],z["object_pose_wxyz"][j],names,collisions=False)
                    for h,s in enumerate(("left","right")):
                        pos,rotation=body(m,s+"_wrist_yaw_link")
                        center=pos+rotation@cmds["contact_anchor"][h]
                        deviations.append(float(np.linalg.norm(center-log[step,h,:3])))
                rec.update(anchor_fk_error_m=max(deviations))
                assert rec["anchor_fk_error_m"]<.00015,rec
            result["entries"].append(rec)
        print(name,len(result["entries"]),flush=True)
    assert len(result["entries"])==len(doc["cases"])
    result["maximum"]={k:max(r[k] for r in result["entries"]) for k in result["entries"][0]
                       if k not in ("clip","variant","slot","steps","episode_sha256")}
    result["complete"]=True
    output.mkdir(parents=True,exist_ok=False)
    (output/"trace.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result["maximum"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("job",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    validate(a.job,a.output)
