"""Measure saved G1 kinematics in the original video and compare to the JOSH human track."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


LANDMARKS = {"pelvis": (0, "pelvis")}
for part, index, body in (("shoulder",16,"shoulder_pitch"), ("elbow",18,"elbow"),
                          ("wrist",20,"wrist_yaw"), ("ankle",7,"ankle_roll")):
    for offset, side in enumerate(("left","right")):
        LANDMARKS[f"{side}_{part}"] = (index+offset, f"{side}_{body}_link")


def project(points, K):
    values = points @ np.swapaxes(np.asarray(K), -1, -2)
    if not np.isfinite(values).all() or (values[...,2] <= 0).any():
        raise ValueError("Invalid or behind-camera landmark")
    return values[...,:2] / values[...,2:]


def landmarks(model, poses, camera):
    import mujoco as mj
    d = mj.MjData(model)
    ids = [model.body(name).id for _, name in LANDMARKS.values()]
    if model.nq != poses.shape[1] or model.jnt_bodyid[0] != model.body("pelvis").id:
        raise ValueError("Expected a free-root DreamControl G1")
    xyz = []
    for row in poses:
        # The free pelvis pose is already in room coordinates. This uses only
        # descendants of the pelvis and never advances a simulator.
        d.qpos[:] = row
        mj.mj_kinematics(model, d)
        xyz.append(d.xpos[ids].copy())
    points = (np.asarray(xyz)-camera["position"]) @ camera["camera_to_world_rotation"]
    return project(points, camera["intrinsics"])


def compare(model, view_file, camera, parent, candidate, width, height):
    with np.load(view_file) as view:
        ref = project(view["camera_joints"][:,[i for i,_ in LANDMARKS.values()]], view["K"])
    base = landmarks(model, parent, camera)
    final = landmarks(model, candidate, camera)
    if base.shape != ref.shape or final.shape != ref.shape:
        raise ValueError("JOSH and robot frame counts differ")
    result = dict(width=width, height=height, frames=len(ref), names=list(LANDMARKS),
                  scope="Source pixels. JOSH SMPL joints are estimates. G1 link origins are approximate anatomical matches.",
                  human_px=ref.round(3).tolist(),parent_px=base.round(3).tolist(),candidate_px=final.round(3).tolist())
    for key, before, after in (("parent_vs_josh",ref,base),("candidate_vs_josh",ref,final),
                               ("candidate_vs_parent",base,final)):
        gap = np.linalg.norm(after-before,axis=-1)
        result[key] = {name:dict(median_px=float(np.median(values)),p95_px=float(np.percentile(values,95)),
                                 peak_frame=int(values.argmax()))
                       for name,values in zip(LANDMARKS,gap.T)}
    return result


def audit_saved(parent, candidate, view, output):
    import mujoco as mj
    paths = [parent/"refined.npz",candidate/"refined.npz",view]
    report = json.loads((candidate/"report.json").read_text())
    if not report["complete"] or report["parent"] != str(parent):
        raise ValueError("Candidate has a different parent")
    scene, = [Path(k) for k in report["input_sha256"] if k.endswith("/scene.xml")]
    paths.append(scene)
    registration, = [Path(k) for k in report["input_sha256"] if k.endswith("/audit.json")]
    paths.append(registration)
    hashes = {str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    for f in (scene,registration,paths[0]):
        if hashes[str(f)] != report["input_sha256"][str(f)]:
            raise ValueError(f"Input has changed: {f}")
    camera = json.loads(registration.read_text())["camera"]
    model = mj.MjModel.from_xml_path(str(scene))
    with np.load(paths[0]) as q, np.load(paths[1]) as y:
        for key in ("time","joint_names"):
            np.testing.assert_array_equal(q[key],y[key])
        if list(y["joint_names"][1:]) != [model.joint(j).name for j in range(1,model.njnt)]:
            raise ValueError("Joint order differs from XML")
        result = compare(model,view,camera,q["qpos"],y["qpos"],
                         int(2*camera["intrinsics"][0][2]),int(2*camera["intrinsics"][1][2]))
    result.update(input_sha256=hashes,clip=report["clip"])
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x") as stream:
        json.dump(result,stream,allow_nan=False)
    print(report["clip"],result["frames"],"frames checked")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","candidate","view","output"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    audit_saved(a.parent.resolve(),a.candidate.resolve(),a.view.resolve(),a.output.resolve())
