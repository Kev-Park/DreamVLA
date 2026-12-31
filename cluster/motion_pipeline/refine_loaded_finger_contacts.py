"""Co-optimize finger and arm contact windows after measured acquisition.

Keep the acquisition prefix, root, legs, scene and independent object trajectory.
Allow bounded finger-shape changes as well as small arm/waist corrections while
retaining proximity of each measured load-bearing pad. Native joint/rate bounds
and exact collision checks remain active. Bake physical finger deltas and the
existing damping compensation into motor references. This local prediction
requires fresh free-object simulation and synchronized source-video review.
"""
import numpy as np
from .refine_measured_task_contacts import MeasuredTaskProblem,main
from .constrained_pickup_refinement import ConstrainedPickupProblem
from .native_hand_bounds import physical_bounds


class LoadedFingerProblem(MeasuredTaskProblem):
    __doc__=__doc__
    editable_fingers=True
    # Re-measure contact dynamics after a bounded local prediction rather than
    # repeatedly extrapolating the same recorded error through many repairs.
    window_pass_limit=3

    def __init__(self,*args):
        super().__init__(*args)
        self.edit_first_frame=self.model.clip['measured_acquired_frame']
        first=self.edit_first_frame;values=self.seed[:,self.indices]
        width=np.array([.4 if j>=36 else .04 if self.names[j-7].startswith('waist_') else .18 for j in self.indices])
        native=physical_bounds(self.model,[self.names[j-7] for j in self.indices])
        self.low[first:]=np.maximum(native[None,:,0],values[first:]-width)
        self.high[first:]=np.minimum(native[None,:,1],values[first:]+width)

    def pair_controllable(self,a,b,i=None,u=0.):
        return ConstrainedPickupProblem.pair_controllable(self,a,b,i,u)


if __name__=='__main__':main(LoadedFingerProblem)
