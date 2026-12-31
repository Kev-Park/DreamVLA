"""Repair residual support collisions after an attributed arm-window failure.

Reuse the existing supported sparse-window solver, with current wrist frames
and fixed physical fingers. Limit pelvis changes to 5 mm and body joint changes
to 0.12 radian around the completed seed. Preserve native motor references.
Independent collision, continuity, visual and fresh native checks remain gates.
"""
import numpy as np
from .supported_carry_clearance import SupportedCarryProblem
from .coupled_support_clearance import main
from .repair_reference_support import wrists


class SupportedPolishProblem(SupportedCarryProblem):
    description=__doc__
    compare_seed=True
    keep_motor_commands=True
    window_pass_limit=4

    def __init__(self,model,parent,seed,objects,names,targets):
        evidence=model.clip.get('constraint_hierarchy_failure')
        assert evidence and any(any('ankle' in b or 'knee' in b or 'hip' in b for b in h['bodies']) for h in evidence['contacts']), 'Support repair requires an attributed unresolved lower-body contact'
        super().__init__(model,seed,objects,names,1,None,None,seed.copy())
        self.parent=parent
        self.targets=wrists(model,seed,objects,names)
        self.dense_grasp=None
        self.grasp=None
        self.grasp_lock=None
        self.plan_guess=None
        width=np.r_[np.full(3,.005),np.full(29,.12)]
        self.low=np.maximum(self.low,seed[:,self.indices]-width)
        self.high=np.minimum(self.high,seed[:,self.indices]+width)

    def solve(self):
        history=[]
        self.add_dense(self.seed);self.add_collisions(self.seed)
        result=self.refine_windows(self.seed.copy(),history)
        np.testing.assert_array_equal(result[0],self.seed[0])
        np.testing.assert_array_equal(result[:,3:7],self.seed[:,3:7])
        np.testing.assert_array_equal(result[:,36:],self.seed[:,36:])
        return result,history


if __name__=='__main__':main(SupportedPolishProblem)
