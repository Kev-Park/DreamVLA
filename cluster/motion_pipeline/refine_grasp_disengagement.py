"""Refine hand and arm disengagement after measured stable placement.

Preserve the observed acquisition and transport prefix, without inheriting its
mechanical acceptance. Once the
object is stably supported near its target, allow bounded physical finger and
arm corrections with native joint/rate constraints. Bake the finger delta and
the existing damping compensation into motor-reference data. Scene, independent
object, root and legs remain fixed. A fresh native replay and three-panel
comparison are mandatory; geometric convergence never approves a pickup.
"""
import numpy as np
from .polish_loaded_grasp import LocalLoadedGraspProblem
from .native_hand_bounds import physical_bounds
from .refine_measured_release import main


class DisengagementProblem(LocalLoadedGraspProblem):
    __doc__=__doc__
    editable_fingers=True

    def __init__(self,*args):
        super().__init__(*args)
        first=self.model.clip['measured_supported_disengagement_frame']
        self.edit_first_frame=first;self.edit_last_frame=len(self.seed)-1
        self.preserve_until=first
        self.locked_slice=np.ix_(np.arange(self.preserve_first,first),36+np.flatnonzero(self.load_bearing_fingers))
        values=self.seed[:,self.indices]
        width=np.array([.4 if j>=36 else .04 if self.names[j-7].startswith('waist_') else .18 for j in self.indices])
        native=physical_bounds(self.model,[self.names[j-7] for j in self.indices])
        self.low[first:]=np.maximum(native[None,:,0],values[first:]-width)
        self.high[first:]=np.minimum(native[None,:,1],values[first:]+width)
        self.wrist_weight=2.;self.orientation_weight=.2


if __name__=='__main__':main(DisengagementProblem)
