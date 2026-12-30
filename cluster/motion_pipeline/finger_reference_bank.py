"""Checksum-bound offline finger-reference proposals for native reconstruction.

Uses the production motion library's frame interpolation. This is diagnostic
reference synthesis, never an expanded policy action space. A selected proposal
must be baked into an ordinary reference and replayed without this bank.
"""
import hashlib
from pathlib import Path
import numpy as np
import torch


class FingerReferenceBank:
    def __init__(self,env,profiles,assignment,groups,names):
        self.env=env;lib=env.motion_lib;ids=env.motion_ids
        self.values=lib.finger_pos[ids].clone()
        self.mask=torch.zeros(len(ids),device=env.device,dtype=torch.bool)
        self.same_base=self.mask.clone();self.specs=[];self.maximum_baseline_error_rad=0.
        manifest=lib.manifest
        for eid,motion in enumerate(assignment):
            slot=int(np.flatnonzero(groups[int(motion)]==eid)[0]);profile=profiles[slot]
            clip=manifest['clips'][int(motion)]
            spec=profile.get('finger_reference_variants',{}).get(clip['clip'])
            self.specs.append(spec)
            if spec is None:continue
            path=Path(spec['path']).expanduser().resolve()
            sha=hashlib.sha256(path.read_bytes()).hexdigest();assert sha==spec['sha256']
            with np.load(path) as z:
                values=z['finger_joint_positions'].copy();clock=z['time'].copy()
                np.testing.assert_array_equal(z['finger_joint_names'],names)
            count=int(lib._motion_num_frames[ids[eid]].item())
            assert values.shape==(count,14) and np.isfinite(values).all()
            np.testing.assert_allclose(clock,np.arange(count)/30,atol=1e-7,rtol=0)
            assert abs(float(clock[-1])-clip['last_timestamp_s'])<1e-6
            self.values[eid,:count]=torch.as_tensor(values,device=env.device,dtype=self.values.dtype)
            self.values[eid,count:]=self.values[eid,count-1]
            self.mask[eid]=True;self.same_base[eid]=sha==clip['reference_sha256']
        self.rows=torch.arange(len(ids),device=env.device)

    def apply(self,reference,clock):
        lib=self.env.motion_lib;ids=self.env.motion_ids
        i,j,u=lib._calc_frame_blend(clock,lib._motion_lengths[ids],lib._motion_num_frames[ids],lib._motion_dt[ids])
        value=torch.lerp(self.values[self.rows,i],self.values[self.rows,j],u[:,None])
        if self.same_base.any():
            error=float(abs(value[self.same_base]-reference[self.same_base]).max())
            self.maximum_baseline_error_rad=max(self.maximum_baseline_error_rad,error)
            assert error<3e-6,('Diagnostic bank differs from identical production reference',error)
        return torch.where(self.mask[:,None],value,reference)
