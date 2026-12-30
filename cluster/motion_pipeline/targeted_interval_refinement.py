"""Refine a declared target interval while preserving all other poses exactly.

Uses the existing dense pose/contact targets, hierarchy and independent audits.
No global placement change or whole-clip reinitialization is performed. This is
useful when a completed acquisition/carry must survive a withdrawal correction.
"""
import numpy as np
from .constrained_pickup_refinement import ConstrainedPickupProblem
from .coupled_support_clearance import main


class TargetedProblem(ConstrainedPickupProblem):
    def __init__(self,*args):
        super().__init__(*args)
        self.edit_first_frame,self.edit_last_frame=self.model.clip['motion_revision_interval_frames']
        assert 0<=self.edit_first_frame<=self.edit_last_frame<len(self.seed)
        if self.grasp_lock:
            self.grasp_lock=dict(self.grasp_lock)
            first,last=self.grasp_lock['interval_frames'];first=max(first,self.edit_first_frame);last=min(last,self.edit_last_frame)
            self.grasp_lock['interval_frames']=[first,last]
            if first>last:self.grasp_lock=None

    def solve(self):
        Q=self.seed.copy();history=[]
        self.add_dense(Q);self.add_collisions(Q);Q=self.initialize_trajectory(Q,history)
        self.add_dense(Q);self.add_collisions(Q);Q=self.initialize_trajectory(Q,history)
        for i in range(self.edit_first_frame,self.edit_last_frame+1):self.project_frame(Q,i)
        Q=self.refine_windows(Q,history)
        np.testing.assert_array_equal(Q[:self.edit_first_frame],self.seed[:self.edit_first_frame])
        np.testing.assert_array_equal(Q[self.edit_last_frame+1:],self.seed[self.edit_last_frame+1:])
        history.append(dict(edited_interval_frames=[self.edit_first_frame,self.edit_last_frame],outside_interval_bitwise_unchanged=True,root_and_legs_unchanged=True))
        return Q,history

    def global_refine(self,Q,history):
        # Continuation must retain the same locked interval as a fresh solve.
        before=Q.copy();self.add_dense(Q);self.add_collisions(Q)
        for i in range(self.edit_first_frame,self.edit_last_frame+1):self.project_frame(Q,i)
        Q=self.refine_windows(Q,history)
        np.testing.assert_array_equal(Q[:self.edit_first_frame],before[:self.edit_first_frame])
        np.testing.assert_array_equal(Q[self.edit_last_frame+1:],before[self.edit_last_frame+1:])
        return Q


if __name__=='__main__':main(TargetedProblem)
