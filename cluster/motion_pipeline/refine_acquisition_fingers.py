"""Repair approach digit contacts without touching a working body approach.

Use an exact-source safe acquisition anchor and the measured prefix only.
Keep root, every body joint and the complete post-anchor physical/motor
schedule fixed. Bounded physical-digit corrections retain source loaded
commands and add only their damping compensation. This is an unqualified
reference proposal, not a new actuation law or a physical pickup witness.
"""
import sys
import numpy as np
from .refine_loaded_finger_contacts import LoadedFingerProblem
from .refine_measured_task_contacts import main
from .constrained_pickup_refinement import ConstrainedPickupProblem


class AcquisitionFingerProblem(LoadedFingerProblem):
    __doc__ = __doc__
    freeze_body = True

    def __init__(self, *args):
        super().__init__(*args)
        assert 'measured_task_edit_last_frame' in self.model.clip
        fixed = ~self.fingers
        values = self.seed[:, self.indices]
        self.low[:, fixed] = values[:, fixed] - 2e-9
        self.high[:, fixed] = values[:, fixed] + 2e-9
        # A small acquisition contact correction must not refit the grasp.
        self.low[:, self.fingers] = np.maximum(self.low[:, self.fingers], values[:, self.fingers]-.12)
        self.high[:, self.fingers] = np.minimum(self.high[:, self.fingers], values[:, self.fingers]+.12)
        self.finger_joints = self.joints[self.fingers]

    def pair_controllable(self, a, b, i=None, u=0.):
        bodies = [int(self.m.geom_bodyid[g]) for g in (a,b)]
        return any(self.model.belongs(bodies[0],int(self.m.jnt_bodyid[j])) !=
                   self.model.belongs(bodies[1],int(self.m.jnt_bodyid[j]))
                   for j in self.finger_joints)


if __name__ == '__main__':
    assert '--acquisition-anchor' in sys.argv, 'A verified unchanged-prefix anchor is required'
    main(AcquisitionFingerProblem)
