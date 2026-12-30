"""Repair fingers first while retaining the measured successful body approach.

The simultaneous fit can trade a small arm rotation for a large fingertip shift,
disrupting an otherwise successful acquisition. Lock body joints throughout this
hierarchy level and edit only bounded physical fingers. Report wrist/body
obstructions as immutable for a later, separately scoped arm repair. Preserve
measured loaded-pad proximity and require a fresh zero-residual native replay.
"""
import numpy as np
from .refine_inverse_drive_contacts import InverseDriveProblem
from .refine_measured_task_contacts import main


class FingerFirstProblem(InverseDriveProblem):
    __doc__=__doc__
    freeze_body=True

    def __init__(self,*args):
        super().__init__(*args)
        fixed=~self.fingers
        values=self.seed[:,self.indices]
        self.low[:,fixed]=values[:,fixed]-2e-9
        self.high[:,fixed]=values[:,fixed]+2e-9
        self.finger_joints=self.joints[self.fingers]

    def pair_controllable(self,a,b,i=None,u=0.):
        bodies=[int(self.m.geom_bodyid[g]) for g in [a,b]]
        return any(self.model.belongs(bodies[0],int(self.m.jnt_bodyid[j]))!=self.model.belongs(bodies[1],int(self.m.jnt_bodyid[j])) for j in self.finger_joints)


if __name__=='__main__':main(FingerFirstProblem)
