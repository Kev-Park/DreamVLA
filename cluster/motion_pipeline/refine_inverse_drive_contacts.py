"""Repair recorded physical grasp poses and reconstruct bounded-drive commands.

Use actual native finger poses as the physical initializer, not a position motor
target or a persistent finger-lag error. Begin a local repair before the first
native unsafe contact, retaining the clear prefix. Preserve measured pad
proximity after acquisition. Limit each prediction to two window sweeps, then
re-measure actual behavior with zero actor residuals. Motor reference synthesis
uses measured implicit-drive torque estimates and existing stiffness/damping;
it does not alter gains, geometry, masses, policy inputs or outputs.
"""
from .refine_loaded_finger_contacts import LoadedFingerProblem
from .refine_measured_task_contacts import main


class InverseDriveProblem(LoadedFingerProblem):
    __doc__=__doc__
    inverse_actuation=True
    window_pass_limit=2


if __name__=='__main__':main(InverseDriveProblem)
