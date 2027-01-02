"""Initial-placement provenance for the free-body reconstruction trials.

The unshifted robot, object, reference and held room are common to all
slots. Translate only the initial robot position, before any dynamics.
"""
from pathlib import Path
import hashlib

import numpy as np


def stance_table(bank, base, copies):
    """First two reference samples for a separately authorized leg refit."""
    if not bank["complete"] or bank.get("online") or bank.get("ramp_approach")!="after_reset_v1":
        raise ValueError("Only a sealed offline motion can supply a starting stance")
    samples, joint_names = [], None
    assert [r["clip"] for r in bank["clips"]]==[f"clip{i:02}" for i in range(1,7)]
    for row in bank["clips"]:
        assert "initial_xy_m" not in row and len(row["variants"])==copies
        path = base/row["file"]
        assert path.parent.resolve()==base.resolve()
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row["sha256"]
        with np.load(path,allow_pickle=False) as a:
            cols=[j for j,n in enumerate(a["names"]) if any(k in n for k in ("hip_","knee_","ankle_"))]
            other=[j for j in range(29) if j not in cols]
            joints=a["names"][cols].tolist()
            assert len(joints)==12 and joint_names in (None,joints)
            joint_names=joints
            body=a["delta"]
            assert not body[:,:4,other].any() and not a["motor"][:,:31].any()
        seq=[]
        for i,name in enumerate(row["variants"]):
            proof=row["support_ik"][name]
            entry=row["starting_stance"].get(name)
            legs=body[i][:,cols]
            assert hashlib.sha256(np.ascontiguousarray(legs,dtype="<f8").tobytes()).hexdigest()==proof["leg_sha256"]
            assert proof["max_position_mm"]<1. and proof["max_rotation_rad"]<.004
            if entry is None:
                assert not legs[:4].any() and proof.get("reset_frames",31)>0
                seq.append(np.zeros((2,15)))
                continue
            assert name not in ("parent","control") and proof["reset_frames"]==0
            assert row["placement_evidence"]["arm_only"] and entry["fixed_feet"]
            xyz=np.asarray(entry["translation_m"],float)
            assert xyz.shape==(3,) and np.linalg.norm(xyz)<=.101 and -.025<=xyz[2]<=0
            assert np.max(abs(legs))<=.395 and np.isfinite(legs).all()
            assert min(entry["sole_mm"])>=-1. and max(entry["sole_mm"])<=5.
            np.testing.assert_array_equal(legs[0],entry["initial_motion_delta_rad"])
            seq.append(np.c_[np.tile(xyz,(2,1)),legs[:2]])
        samples.append(np.stack(seq))
    return dict(joints=joint_names,first_two_frames=np.stack(samples).tolist())


def verify_stance(refs,clips,groups,table,robot,obj,dof,names):
    """Read back simulator positions before the first free substep."""
    checks={}
    for j,(clip,env_ids) in enumerate(zip(clips,groups,strict=True)):
        with np.load(Path(refs)/clip["reference"],allow_pickle=False) as z:
            base=z["root_pose_wxyz"][0,:3]
            target=z["object_pose_wxyz"][0,:3]
            body=z["body_joint_positions"][0]
            order=z["body_joint_names"].tolist()
        subset=[order.index(n) for n in table["joints"]]
        physical=[names.index(n) for n in order]
        out=[]
        for i,env in enumerate(env_ids):
            x=np.array(table["first_two_frames"][j][i][0])
            joints=body.copy()
            joints[subset]+=x[3:]
            np.testing.assert_allclose(robot[env],base+x[:3],atol=1e-5,rtol=0)
            np.testing.assert_allclose(obj[env],target,atol=1e-5,rtol=0)
            np.testing.assert_allclose(dof[env,physical],joints,atol=2e-5,rtol=0)
            out.append(dict(env_id=int(env),robot=robot[env].tolist(),object=obj[env].tolist(),
                            body=dof[env,physical].tolist(),translation_m=x[:3].tolist()))
        checks[clip["clip"]]=out
    return dict(cases=checks,verified=True)


def offsets(bank, copies):
    clips = bank["clips"]
    if not bank["complete"] or [r["clip"] for r in clips] != [f"clip{i:02}" for i in range(1,7)]:
        raise ValueError("Placement table must specify all six scenes in order")
    result = []
    for row in clips:
        labels = row["variants"]
        table = row["initial_xy_m"]
        if set(labels)!=set(table) or len(labels)!=copies:
            raise ValueError("Per-command placement mapping is incomplete")
        if any(table["control"]) or any(table.get("parent",[])):
            raise ValueError("A control or parent must begin at the original placement")
        xy = np.asarray([table[k] for k in labels],float)
        if xy.shape!=(copies,2) or not np.isfinite(xy).all() or np.linalg.norm(xy,axis=1).max()>.100001:
            raise ValueError("Invalid planar adjustment")
        if xy.any() and not row.get("placement_evidence"):
            raise ValueError("First record failed arm-only trials and measured drift")
        result.append(xy)
    return np.stack(result)


def verify_reset(refs, clips, groups, shifts, robot, obj):
    """Check simulator state after reset, before the first action."""
    data = {}
    for j,(clip,env_ids) in enumerate(zip(clips,groups,strict=True)):
        poses = []
        with np.load(Path(refs)/clip["reference"],allow_pickle=False) as z:
            original_robot = z["root_pose_wxyz"][0,:3]
            original_obj = z["object_pose_wxyz"][0,:3]
        for i,env in enumerate(env_ids):
            dx = shifts[j,i]
            np.testing.assert_allclose(robot[env],original_robot+np.r_[dx,0.],atol=.00001,rtol=0)
            np.testing.assert_allclose(obj[env],original_obj,atol=.00001,rtol=0)
            poses.append(dict(env_id=int(env),translation_xy_m=dx.tolist(),
                              initial_robot_m=robot[env].tolist(),initial_object_m=obj[env].tolist()))
        data[clip["clip"]] = poses
    return dict(method=__doc__,cases=data)
