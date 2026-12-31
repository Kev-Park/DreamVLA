"""Drive sparse arm windows from between-frame wrist failures as well as contact.

Retain the established measured-grasp/self-clearance hierarchy. Explicitly
select dense wrist failures even where the nominal frame collision scan is
clear, so the existing hard Cartesian rows are actually visited. No finger,
motor, root, lower-body, object, scene or timebase change. Independent native
pickup and visual/collision/continuity checks remain mandatory.
"""
from .refine_measured_self_clearance import RigidHandSelfClearance,main
from .cartesian_body_clearance import add_interpolated_wrist_intervals


class DenseWristClearance(RigidHandSelfClearance):
    __doc__=__doc__
    window_pass_limit=6

    def __init__(self,*args):
        super().__init__(*args)
        self.fixed_wrist_frame_scope['interpolation_failures_independently_select_windows']=True

    def bad_intervals(self,Q):
        bad,worst=super().bad_intervals(Q)
        return add_interpolated_wrist_intervals(self,Q,bad,worst)


if __name__=='__main__':main(DenseWristClearance)
