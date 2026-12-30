"""Clear local arm obstructions after an attributed supported-body repair.

Keep root and legs fixed and preserve measured loaded fingers and wrist frames.
Use only the existing arm-window hierarchy for the remaining geometry. This
does not invoke a new global placement or whole-trajectory grasp initialization.
"""
import numpy as np
from .cartesian_body_clearance import CartesianBodyProblem
from .coupled_support_clearance import main


class LocalLoadedGraspProblem(CartesianBodyProblem):
    description=__doc__

    def __init__(self,*args):
        super().__init__(*args)
        # This layer repairs the passive arm after the loaded active arm and
        # supported body have already been restored. Freeing the waist lets a
        # cheaper passive-arm step displace the working gripper, only to fail
        # its Cartesian filter. Keep that established branch exact instead.
        self.fixed_columns=np.array([j for j in self.indices if self.names[j-7].startswith('waist_') or any(self.names[j-7].startswith(s+'_') for s in self.model.clip['active_hands'])])
        for j in self.fixed_columns:
            k=np.flatnonzero(self.indices==j)[0];self.low[:,k]=self.seed[:,j]-2e-9;self.high[:,k]=self.seed[:,j]+2e-9

    def restore_locked_grasp(self,Q):
        Q=super().restore_locked_grasp(Q);Q[:,self.fixed_columns]=self.seed[:,self.fixed_columns]
        return Q

    def global_refine(self,Q,history):
        self.add_dense(Q);self.add_collisions(Q)
        result=self.refine_windows(Q.copy(),history)
        result[self.locked_slice]=self.seed[self.locked_slice]
        result[:,self.fixed_columns]=self.seed[:,self.fixed_columns]
        return result


if __name__=='__main__':main(LocalLoadedGraspProblem)
