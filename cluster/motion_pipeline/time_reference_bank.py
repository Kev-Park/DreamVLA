"""MotionLib-compatible playback of dense diagnostic time changes.

Use only the fields consumed by the native replay. All 30 Hz source samples
are already materialized numerically. Never alter the training library,
simulated object, contact filters, or the reset.
"""
import hashlib
from pathlib import Path
import numpy as np
import torch


class TimeReferenceBank:
    def __init__(self, env, spec, groups, lengths):
        lib = env.motion_lib
        self.spec = spec
        path = Path(spec["path"]).expanduser()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"]
        ci, = [i for i,c in enumerate(lib.manifest["clips"]) if c["clip"]==spec["clip"]]
        assert lib.manifest["clips"][ci]["reference_sha256"] == spec["reference_sha256"]
        self.lib = lib
        self.ids = torch.as_tensor(groups[ci],device=env.device)
        self.rows = torch.arange(len(self.ids),device=env.device)
        with np.load(path) as z:
            count,data = z["lengths"],z["data"]
        assert data.shape == (len(self.ids),max(count),57)
        assert len(count)==len(self.ids) and np.isfinite(data).all()
        self.count = torch.as_tensor(count,device=env.device,dtype=torch.int32)
        self.data = torch.as_tensor(data,device=env.device,dtype=lib.dof_pos.dtype)
        self.dt = lib._motion_dt[env.motion_ids[self.ids]]
        self.lengths = (self.count-1)*self.dt
        original = torch.cat([lib.transl[ci,:2],lib.quats[ci,:2],lib.dof_pos[ci,:2],
                              lib.finger_pos[ci,:2],lib.object_poses[ci,:2]],dim=-1)
        assert torch.equal(self.data[:,:2],original.expand(len(count),-1,-1))
        assert not torch.count_nonzero(lib.offsets)
        lengths[self.ids] = self.lengths
        self.end = {int(i):(int(n)-1)/30 for i,n in zip(groups[ci],count)}

    def apply(self,state,clock):
        from isaac_utils.rotations import slerp
        i,j,u = self.lib._calc_frame_blend(clock[self.ids],self.lengths,self.count,self.dt)
        u = u.unsqueeze(-1)
        a,b = self.data[self.rows,i],self.data[self.rows,j]
        def linear(lo,hi):
            return (1.-u)*a[:,lo:hi] + u*b[:,lo:hi]
        state["root_pos"][self.ids] = linear(0,3)
        state["root_rot"][self.ids] = slerp(a[:,3:7],b[:,3:7],u)
        state["dof_pos"][self.ids] = linear(7,36)
        state["finger_pos"][self.ids] = torch.lerp(a[:,36:50],b[:,36:50],u)
        state["object_poses"][self.ids] = torch.cat((linear(50,53),slerp(a[:,53:57],b[:,53:57],u)),dim=-1)
