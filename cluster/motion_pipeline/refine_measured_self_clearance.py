"""Clear measured arm/torso self-contact without changing the hand paths.

Retain the demonstrated loaded wrist frames and physical fingers throughout
the correction. Use arm redundancy and the existing bounded waist freedom;
root, legs, object, clock and motor commands remain exact. Hand/object contacts
are immutable at this hierarchy level and remain in the independent audit.
This stage cannot qualify a grasp or repair finger preload by moving the hand.
"""
from .refine_measured_task_contacts import MeasuredTaskProblem,main
from .cartesian_body_clearance import CartesianBodyProblem


class RigidHandSelfClearance(MeasuredTaskProblem):
    __doc__=__doc__

    def __init__(self,*args):
        super().__init__(*args)
        anchor=self.model.clip['retained_native_grasp']['anchor_frame']
        self.edit_first_frame=max(self.edit_first_frame,anchor+1)
        self.preserve_first=anchor
        self.preserve_until=len(self.seed)
        self.fixed_wrist_frame_scope=dict(first_frame=anchor,last_frame=len(self.seed)-1,
            nominal_position_tolerance_m=.0001,nominal_rotation_tolerance_rad=.001,
            physical_fingers_motor_commands_and_world_hand_paths_preserved=True)

    def pair_controllable(self,a,b,i=None,u=0.):
        if 'object' in [self.model.kinds[a],self.model.kinds[b]]:
            return False
        return super().pair_controllable(a,b,i,u)

    interpolated_grasp_target=CartesianBodyProblem.interpolated_grasp_target
    hard_task_rows=CartesianBodyProblem.hard_task_rows


if __name__=='__main__':main(RigidHandSelfClearance)
