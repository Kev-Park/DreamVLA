"""Parallel, temporary arm proposals for the reconstruction probe only.

No mutation of the production motion library, reset state, physics, or hand
commands. As for finger sweeps a selected proposal must be materialized and
requalified without the diagnostic bank.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch


def interpolate(values, rows, i, j, u):
    # Match MotionLibBase arithmetic, including floating point ordering.
    u = u.unsqueeze(-1)
    return (1. - u) * values[rows, i] + u * values[rows, j]


class ArmReferenceBank:
    def __init__(self, env, settings, assignment, groups):
        self.lib, self.ids = env.motion_lib, env.motion_ids
        self.values = self.lib.dof_pos[self.ids].clone()
        self.rows = torch.arange(len(self.ids), device=env.device)
        self.mask = torch.zeros_like(self.rows, dtype=torch.bool)
        self.specs = []
        for spec in settings:
            path = Path(spec["path"]).expanduser().resolve()
            assert hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"]
            motion, = [i for i, c in enumerate(self.lib.manifest["clips"]) if c["clip"] == spec["clip"]]
            clip = self.lib.manifest["clips"][motion]
            assert spec["reference_sha256"] == clip["reference_sha256"]
            ids = groups[motion]
            assert (assignment[ids] == motion).all() and not self.mask[ids].any()
            count = int(self.lib._motion_num_frames[motion].item())
            with np.load(path) as z:
                np.testing.assert_array_equal(z["joint_names"], self.lib.joint_names)
                np.testing.assert_allclose(z["time"], np.arange(count)/30, atol=1e-7, rtol=0)
                values = z["body"]
            assert values.shape == (len(ids), count, 29) and np.isfinite(values).all()
            vv = torch.as_tensor(values, device=env.device, dtype=self.values.dtype)
            original = self.values[ids, :count]
            # Identical reset and initial velocity. A failed arm-only reach
            # must be documented before a bounded waist adjustment is allowed.
            fixed = [i for i, name in enumerate(self.lib.joint_names)
                     if not any(k in name for k in ("shoulder_", "elbow_", "wrist_"))]
            if spec.get("waist_evidence"):
                assert isinstance(spec["waist_evidence"], str)
                waist = [i for i in fixed if self.lib.joint_names[i].startswith("waist_")]
                assert len(waist) == 3
                assert abs(vv[:,:,waist] - original[:,:,waist]).max().item() < .16
                fixed = [i for i in fixed if i not in waist]
            assert torch.equal(vv[:, :2], original[:, :2])
            assert torch.equal(vv[:, :, fixed], original[:, :, fixed])
            assert abs(vv - original).max().item() < .40
            assert abs(vv[:,1:] - vv[:,:-1]).max().item() < .2402
            self.values[ids, :count] = vv
            self.values[ids, count:] = vv[:, -1:]
            self.mask[ids] = True
            self.specs.append(spec)

    def apply(self, source, clock):
        lib, ids = self.lib, self.ids
        i, j, u = lib._calc_frame_blend(clock, lib._motion_lengths[ids],
                                        lib._motion_num_frames[ids], lib._motion_dt[ids])
        value = interpolate(self.values, self.rows, i, j, u)
        return torch.where(self.mask[:, None], value, source)
