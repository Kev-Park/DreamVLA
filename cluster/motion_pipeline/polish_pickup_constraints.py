"""Polish a completed fit without repeating grasp fitting or target generation."""
from .constrained_pickup_refinement import ConstrainedPickupProblem
from .repair_reference_support import wrists
from .coupled_support_clearance import main


class PolishProblem(ConstrainedPickupProblem):
    def __init__(self,*args):
        super().__init__(*args)
        self.plan_guess=None
        self.targets=wrists(self.model,self.seed,self.objects,self.names)
        self.posture_target=self.seed[:,self.indices].copy()

    def initialize_trajectory(self,Q,history):
        # The source is already a completed, attributed worker. Preserve it as
        # the failed-arm witness if a placement repair becomes necessary.
        if not hasattr(self,'last_initialization_file'):
            import numpy as np
            file=self.output_dir/'polish_initialization.npz'
            np.savez(file,time=self.clock,qpos=Q,object_pose_wxyz=self.objects,joint_names=np.array(self.names))
            self.last_initialization_file=file
        return Q

    def global_refine(self,Q,history):
        # The parent has already been fitted. Reprojecting every pose can alter
        # a working grasp while repairing an unrelated initial collision. Keep
        # all changes local to audited violations and their smooth boundaries.
        self.add_dense(Q);self.add_collisions(Q)
        return self.refine_windows(Q.copy(),history)


if __name__=='__main__':main(PolishProblem)
