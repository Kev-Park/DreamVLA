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
from .reference_diagnostics import digest


class NativeTrackingClearance:
    def __init__(self,problem,spec):
        self.P=problem;file=Path(spec['path']);assert digest(file)==spec['sha256']
        assert spec['source_reference_sha256']==problem.model.clip['reference_sha256'],'Tracking scenario needs regeneration for this parent motion'
        with np.load(file) as z:
            self.time=z['time'].copy();self.error=z['finger_error'].copy();self.names=z['finger_names'].tolist()
        assert self.error.shape==(len(self.time),14) and np.isfinite(self.error).all()
        self.address=np.array([problem.m.jnt_qposadr[problem.m.joint(n).id] for n in self.names])
        self.spec=spec

    def eligible(self,a,b,i=None,u=0.):
        kinds=[self.P.model.kinds[a],self.P.model.kinds[b]]
        if 'robot' not in kinds:return False
        if 'object' not in kinds:return True
        if i is None:return False
        stamp=(1-u)*self.P.clock[i]+u*self.P.clock[min(i+1,len(self.P.clock)-1)]
        return stamp<self.spec.get('object_guard_until_s',0.)-1e-9

    def apply(self,i,u=0.):
        P=self.P;stamp=(1-u)*P.clock[i]+u*P.clock[min(i+1,len(P.clock)-1)]
        previous=P.d.qpos.copy()
        P.d.qpos[self.address]+=np.array([np.interp(stamp,self.time,self.error[:,j]) for j in range(14)])
        mj.mj_kinematics(P.m,P.d);mj.mj_comPos(P.m,P.d)
        return previous

    def restore(self,previous):
        P=self.P;P.d.qpos[:]=previous;mj.mj_kinematics(P.m,P.d);mj.mj_comPos(P.m,P.d)
