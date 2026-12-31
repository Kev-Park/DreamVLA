"""Polish an already generated interval without reinitializing its trajectory."""
import numpy as np
from .polish_pickup_constraints import PolishProblem
from .coupled_support_clearance import main


class IntervalPolishProblem(PolishProblem):
    description=__doc__

    def __init__(self,*args):
        super().__init__(*args)
        self.edit_first_frame,self.edit_last_frame=self.model.clip['motion_revision_interval_frames']
        assert 0<=self.edit_first_frame<=self.edit_last_frame<len(self.seed)

    def global_refine(self,Q,history):
        before=Q.copy();result=super().global_refine(Q,history)
        np.testing.assert_array_equal(result[:self.edit_first_frame],before[:self.edit_first_frame])
        np.testing.assert_array_equal(result[self.edit_last_frame+1:],before[self.edit_last_frame+1:])
        return result


if __name__=='__main__':main(IntervalPolishProblem)
