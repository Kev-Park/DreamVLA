"""Initial-placement provenance for the free-body reconstruction trials.

The unshifted robot, object, reference and held room are common to all
slots. Translate only the initial robot position, before any dynamics.
"""
from pathlib import Path

import numpy as np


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
