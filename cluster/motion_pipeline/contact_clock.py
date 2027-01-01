"""Local timing hypotheses for a measured reach.

Stretch a small interval about a contact, or shorten unsupported waiting
after the task, without moving the scene or changing a controller. Keep the
original 30 Hz supports outside changed spans, including their sub-frame
positions in the input video. No trajectory inherits the source's status.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from .assemble_reference_context import validate_six_scene_references, digest
from .retime_after_acquisition import resample
from .retime_complete_pickup import preserve_nominal_drive_load
from .prepare_load_transfer import pulse


def time_map(time, intervals):
    """Map frame boundaries to a monotone new clock. Match the tail exactly."""
    np.testing.assert_allclose(time, np.arange(len(time))/30, rtol=0., atol=1.e-7)
    mid = .5*(time[1:]+time[:-1])
    duration = np.ones(len(mid))
    for v in intervals:
        a,b,c,d = v["span_s"]
        assert time[2] <= a < b <= c < d <= time[-1]
        weight = pulse(mid,a,b,c,d)
        assert weight.sum() > 0.
        ticks = v["frames"]
        assert int(ticks) == ticks
        duration += ticks * weight / weight.sum()
    assert .30 < min(duration) <= max(duration) < 4.05
    warped = np.r_[0.,np.cumsum(duration)]
    ii = np.abs(warped-np.rint(warped)) < 1.e-8
    warped[ii] = np.rint(warped[ii])
    assert warped[-1] == int(warped[-1])
    frame = np.arange(int(warped[-1])+1)
    clock = frame/30
    source = np.interp(frame,warped,time)
    assert min(np.diff(source)) > 0.
    return clock, source, np.rint(warped).astype(int)


def change(old, design, gain):
    windows = design["windows"]
    t, source, mapping = time_map(old["time"],windows)
    anchor = np.floor(min(v["span_s"][0] for v in windows)*30)/30
    new = resample(old,t,source,anchor)
    # Preserve every exactly aligned frame. Slerp can flip the sign of an
    # equivalent quaternion. Preserve continuity in the new samples as well.
    src = np.rint(source*30).astype(int)
    exact = np.flatnonzero(abs(source*30-src)<1.e-7)
    for key in ["root_pose_wxyz","object_pose_wxyz","object_pose_wxyz_extracted_prior"]:
        if key not in old:
            continue
        from scipy.spatial.transform import Rotation, Slerp
        if key.endswith("_prior"):
            rot = Slerp(old["time"],Rotation.from_quat(old[key][:,[4,5,6,3]]))(source)
            new[key][:,3:7] = rot.as_quat()[:,[3,0,1,2]]
        new[key][exact] = old[key][src[exact]]
        # Only flip quaternion signs at interpolated poses.
        raw = new[key][:,3:7]
        signs = np.sign(np.sum(raw[1:]*raw[:-1],axis=1))
        if (signs < 0).any():
            assert (signs != 0).all()
            raw[1:] *= np.cumprod(signs)[:,None]
    if design.get("damping"):
        rate = np.gradient(source,t)[:,None]
        rate[abs(rate-1.) < 1.e-7] = 1.
        corrected, _ = preserve_nominal_drive_load(new,old,source,rate,gain)
        new["finger_joint_positions"] = corrected
    assert np.diff(new["source_video_time_s"]).min() > -1.e-7
    assert abs(np.diff(new["body_joint_positions"],axis=0)).max() < .2402
    for key in ["body_joint_positions","root_pose_wxyz","finger_joint_positions","object_pose_wxyz"]:
        np.testing.assert_array_equal(new[key][:2],old[key][:2])
        np.testing.assert_allclose(new[key][-1],old[key][-1],atol=1.e-7)
    return new,mapping


def motion_table(arrays):
    return np.column_stack([arrays[k] for k in ("root_pose_wxyz","body_joint_positions",
                                               "finger_joint_positions","object_pose_wxyz")])


def recorded_gain(meta):
    """Read the recipient actuator calibration, including a registered reach."""
    previous = meta.get("registered_grip_path",{})
    native = meta.get("native_reference_selection",{})
    earlier = previous.get("earlier_native_reference_selection",{})
    available = [meta.get("finger_motor_reference"), native.get("historical_finger_motor_reference"),
                 previous.get("earlier_finger_motor_reference"), earlier.get("historical_finger_motor_reference")]
    gains = [np.asarray(x["velocity_feedforward"]["kd_over_kp_seconds"],float)
             for x in available if x and "velocity_feedforward" in x]
    if not gains or any(g.shape!=(14,) or not np.isfinite(g).all() or min(g)<=0 for g in gains):
        raise ValueError("Missing valid recipient hand calibration")
    for g in gains[1:]:
        np.testing.assert_array_equal(g,gains[0])
    return gains[0]


def prepare(tgt, bundle, meta, old, designs, gain):
    tgt.mkdir()
    tables = []
    for x in designs:
        arrays,_ = change(old,x,gain)
        tables.append(motion_table(arrays))
    lengths = np.array([len(x) for x in tables])
    width = max(lengths)
    matrix = np.stack([np.pad(x,[(0,width-len(x)),(0,0)],mode="edge") for x in tables])
    p = tgt/"timing.npz"
    np.savez(p,lengths=lengths,data=matrix)
    spec = dict(clip=meta["clip"],reference_sha256=meta["reference_sha256"],path=str(p.resolve()),
        sha256=digest(p),designs=designs,kd_over_kp_s=gain.tolist())
    k = int(meta["clip"][-2:])-1
    d = dict(bundle)
    d.pop("full_pickup_validation",None)
    d.update(physics_validated=False,pickup_probe=dict(record_env_ids=list(range(k,192,6)),
        profiles=[dict(label=f"timing_{i}",parameters=[0.]*8) for i in range(32)],time_reference_bank=spec))
    (tgt/"bundle.json").write_text(json.dumps(d,indent=2))
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output","assets","spec"):
        parser.add_argument("--"+key,type=Path,required=True)
    a = parser.parse_args()
    inputs = json.loads(a.spec.read_text())
    bundle = json.loads(a.assets.read_text())
    mf = validate_six_scene_references(bundle)
    meta, = [x for x in mf["clips"] if x["clip"] == inputs["clip"]]
    with np.load(Path(bundle["reference_dir"])/meta["reference"]) as z:
        old = dict(z)
    gain = recorded_gain(meta)
    a.output.mkdir(parents=True,exist_ok=False)
    report = dict(complete=False,method=__doc__,source_sha256=digest(a.assets),spec=inputs,groups=[])
    for j,group in enumerate(inputs["groups"]):
        params = group["windows"]
        configs = []
        for k,v in enumerate(qmc.Sobol(len(params)+1,scramble=True,seed=1046+j).random_base2(5)):
            w = []
            for z,term in zip(v,params):
                lo,hi = term["frames"]
                w.append(dict(span_s=term["span_s"],frames=int(round(lo+(hi-lo)*z))))
            control = k == inputs["control_slot"]
            if control:
                for win in w:
                    win["frames"] = 0
            configs.append(dict(windows=w,damping=bool(not control and group["damping"] and v[-1]>.5)))
        report["groups"].append(prepare(a.output/f"group{j}",bundle,meta,old,configs,gain))
    report["complete"]=True
    (a.output/"report.json").write_text(json.dumps(report,indent=2))
    print("TIME_BANKS",meta["clip"],len(report["groups"]),flush=True)


if __name__=="__main__":
    main()
