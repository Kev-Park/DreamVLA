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

    def global_refine(self,Q,history):
        self.add_dense(Q);self.add_collisions(Q)
        result=self.refine_windows(Q.copy(),history)
        result[self.locked_slice]=self.seed[self.locked_slice]
        return result


if __name__=='__main__':main(LocalLoadedGraspProblem)
