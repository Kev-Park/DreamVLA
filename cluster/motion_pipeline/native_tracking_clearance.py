"""Scenario clearance using measured finger tracking errors from a native replay.

The perturbation is a local prediction, not a simulation certificate. It only
guards robot/room and robot/self clearance, plus hand/object clearance before
the attributed acquisition time. It does not remove intended loaded contacts or
fit the independent object path to a failed simulation.
"""
import json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation,Slerp
from .reference_diagnostics import digest


class NativeTrackingClearance:
    def __init__(self,problem,spec):
        self.P=problem;file=Path(spec['path']);assert digest(file)==spec['sha256']
        assert spec['source_reference_sha256']==problem.model.clip['reference_sha256'],'Tracking scenario needs regeneration for this parent motion'
        with np.load(file) as z:
            self.time=z['time'].copy();self.error=z['finger_error'].copy();self.names=z['finger_names'].tolist()
            self.object_error=z['object_position_error_world'].copy() if 'object_position_error_world' in z else None
            self.object_rotation=Slerp(self.time,Rotation.from_quat(z['object_rotation_error_wxyz'][:,[1,2,3,0]])) if self.object_error is not None else None
        assert self.error.shape==(len(self.time),14) and np.isfinite(self.error).all()
        self.address=np.array([problem.m.jnt_qposadr[problem.m.joint(n).id] for n in self.names])
        self.spec=spec

    def eligible(self,a,b,i=None,u=0.):
        kinds=[self.P.model.kinds[a],self.P.model.kinds[b]]
        if 'robot' not in kinds:return False
        if 'object' not in kinds:return True
        if i is None:return False
        stamp=(1-u)*self.P.clock[i]+u*self.P.clock[min(i+1,len(self.P.clock)-1)]
        if stamp<self.spec.get('object_guard_until_s',0.)-1e-9:return True
        if stamp>=self.spec.get('object_guard_after_s',float('inf')):return True
        if self.object_error is None:return False
        bodies=[self.P.m.body(self.P.m.geom_bodyid[g]).name for g in [a,b]]
        return not any(any(b.startswith(s+'_hand_') or b in [s+'_wrist_yaw_link',s+'_rubber_hand'] for s in self.P.model.clip['active_hands']) for b in bodies)

    def apply(self,i,u=0.):
        P=self.P;stamp=(1-u)*P.clock[i]+u*P.clock[min(i+1,len(P.clock)-1)]
        previous=(P.d.qpos.copy(),P.d.mocap_pos.copy(),P.d.mocap_quat.copy())
        P.d.qpos[self.address]+=np.array([np.interp(stamp,self.time,self.error[:,j]) for j in range(14)])
        if self.object_error is not None:
            position=np.array([np.interp(stamp,self.time,self.object_error[:,j]) for j in range(3)])
            P.d.mocap_pos[P.model.mocap]+=P.model.R.T@position
            delta=self.object_rotation([np.clip(stamp,self.time[0],self.time[-1])])[0]
            basis=Rotation.from_matrix(P.model.R);native=Rotation.from_quat(P.d.mocap_quat[P.model.mocap][[1,2,3,0]])
            P.d.mocap_quat[P.model.mocap]=(basis.inv()*delta*basis*native).as_quat()[[3,0,1,2]]
        mj.mj_kinematics(P.m,P.d);mj.mj_comPos(P.m,P.d)
        return previous

    def restore(self,previous):
        P=self.P;P.d.qpos[:],P.d.mocap_pos[:],P.d.mocap_quat[:]=previous;mj.mj_kinematics(P.m,P.d);mj.mj_comPos(P.m,P.d)
