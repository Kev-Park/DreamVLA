"""Clear local arm obstructions after an attributed supported-body repair.

Keep root and legs fixed and preserve measured loaded fingers and wrist frames.
Use only the existing arm-window hierarchy for the remaining geometry. This
does not invoke a new global placement or whole-trajectory grasp initialization.
"""
import numpy as np
from .cartesian_body_clearance import CartesianBodyProblem
from .coupled_support_clearance import main


class LocalLoadedGraspProblem(CartesianBodyProblem):
    description=__doc__

    def __init__(self,*args):
        model=args[0];evidence=model.clip.get('constraint_hierarchy_failure',{})
        contacts=evidence.get('contacts',[]);inactive=set(['left','right'])-set(model.clip['active_hands'])
        def implicated(hit,side):return any(b.startswith(side+'_') and any(k in b for k in ['shoulder','elbow','wrist','hand']) for b in hit['bodies'])
        sides={s for s in inactive if any(implicated(h,s) for h in contacts)}
        if sides and contacts and all(any(implicated(h,s) for s in sides) for h in contacts):
            self.passive_only_scope=sides
        super().__init__(*args)
        interval=self.model.clip.get('motion_revision_interval_frames')
        if interval:
            self.edit_first_frame,self.edit_last_frame=interval
            assert 0<=self.edit_first_frame<=self.edit_last_frame<len(self.seed)

    def global_refine(self,Q,history):
        self.add_dense(Q);self.add_collisions(Q)
        result=self.refine_windows(Q.copy(),history)
        result[self.locked_slice]=self.seed[self.locked_slice]
        return result


if __name__=='__main__':main(LocalLoadedGraspProblem)
