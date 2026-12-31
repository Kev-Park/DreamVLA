"""Seed supported withdrawal along measured contact normals, then clear windows.

Preserve acquisition, carry, root/legs, finger targets/drives, independent object
and scene. Lift the offending hand away from its measured release contact;
do not return to the source path until its complete hand geometry is clear.
Use existing bounded arm IK and sparse clearance windows. This is an offline
reference proposal requiring full native and synchronized visual qualification.
"""
import json
from pathlib import Path
import numpy as np
from .refine_measured_release import FixedMotorReleaseProblem,main
from .cartesian_body_clearance import CartesianBodyProblem
from .retain_acquired_grasp import smooth


class ContactNormalRelease(FixedMotorReleaseProblem):
    __doc__=__doc__
    window_pass_limit=3

    def __init__(self,*args):
        super().__init__(*args)
        spec=self.tracking_clearance.spec;trace=Path(spec['source_data'])
        raw=json.loads((trace.parent/'report.json').read_text())
        opening=self.preserve_until;clock=self.clock
        neutral=min(len(clock)-1,self.model.clip['contact_release_evidence']['neutral_return_frame'])
        assert clock[neutral]>clock[opening]+.6
        with np.load(trace) as z:
            stamps=z['time'];depth=np.maximum(0.,-z['native_contact_min_separation'])
            measured_q=z['qpos'].copy();measured_o=z['object_pose_wxyz'].copy()
        proposal=[]
        for side in self.model.clip['active_hands']:
            columns=[j for j,n in enumerate(raw['robot_contact_filter_bodies']) if n.startswith(side+'_hand_') or n in [side+'_wrist_yaw_link',side+'_rubber_hand']]
            take=(stamps>=clock[opening])&(stamps<=clock[neutral])
            selected=np.where(take[:,None],depth[:,columns],0.)
            k,j=np.unravel_index(selected.argmax(),selected.shape);penetration=float(selected[k,j])
            if penetration<=.003:continue
            body=raw['robot_contact_filter_bodies'][columns[j]]
            geoms=[g for g,kind in enumerate(self.model.kinds) if kind=='robot' and self.model.enabled(g) and self.m.body(self.m.geom_bodyid[g]).name==body]
            self.model.pose(measured_q[k],measured_o[k],self.names,collisions=False)
            hit=self.model.gaps(geoms,distance_limit=10.);assert hit['pair'] is not None
            points=np.asarray(hit['witness_world']);direction=points[0]-points[1]
            if abs(hit['gap_m'])>1e-8:direction/=hit['gap_m']
            wrist=self.m.body(side+'_wrist_yaw_link').id
            outward=self.model.R@self.d.xpos[wrist]+self.model.t-measured_o[k,:3]
            if direction@outward<0:direction=-direction
            if np.linalg.norm(direction)<1e-8:direction=outward
            direction/=np.linalg.norm(direction)
            # A separating direction into the support surface is not a release.
            direction[2]=max(direction[2],.35);direction/=np.linalg.norm(direction)
            amount=min(.05,max(.025,2*penetration+.01))
            hand=np.unique(np.concatenate(list(self.model.hands[side].values())))
            clear=None
            for i in range(opening+1,neutral+1):
                self.model.pose(self.seed[i],self.objects[i],self.names,collisions=False)
                if self.model.gaps(hand,distance_limit=10.)['gap_m']>amount+.01:
                    clear=i;break
            assert clear is not None,'No clear source withdrawal endpoint; repair the source task path before using local release guidance'
            rise=min(.5,(clock[clear]-clock[opening])*.6)
            finish=min(clock[neutral],clock[clear]+.5);assert finish>clock[clear]
            amplitude=smooth((clock-clock[opening])/rise)*(1-smooth((clock-clock[clear])/(finish-clock[clear])))
            for i,(position,basis) in enumerate(self.targets[side]):
                self.targets[side][i]=(position+self.model.R.T@(amount*amplitude[i]*direction),basis)
            proposal.append(dict(side=side,measured_contact_body=body,worst_sdk_time_s=float(stamps[k]),worst_sdk_depth_m=penetration,geometric_contact=hit,separating_direction_world=direction.tolist(),maximum_withdrawal_m=amount,rise_s=rise,source_hand_clear_time_s=float(clock[clear]),blend_back_finish_s=float(finish)))
        assert proposal,'No excessive measured supported-release contact to guide'
        self.withdrawal_proposal=dict(method=__doc__,hands=proposal,all_finger_channels_fixed=True,root_legs_object_scene_clock_fixed=True,source_arm_bounds_rad=.18,waist_bounds_rad=.04)

    def global_refine(self,Q,history):
        self.plan_guess=dict(method='Measured contact-normal withdrawal initializer')
        result=CartesianBodyProblem.initialize_trajectory(self,Q.copy(),history)
        result[:self.edit_first_frame]=self.seed[:self.edit_first_frame]
        result[:,36:]=self.seed[:,36:]
        self.add_dense(result);self.add_collisions(result)
        return self.refine_windows(result,history)


if __name__=='__main__':main(ContactNormalRelease)
