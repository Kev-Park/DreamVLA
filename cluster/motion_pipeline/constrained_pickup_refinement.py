"""Minimal trajectory projection with explicit geometric clearance constraints.

Keep the root/lower body fixed. Use overlapping local windows only where a
collision or rate violation remains. Candidate acceptance is always determined
by a separate full 240-Hz audit, never optimizer convergence alone.
"""
import numpy as np
import json,hashlib
import mujoco as mj
from scipy.optimize import minimize,Bounds,LinearConstraint
from scipy.sparse import diags,kron,eye
from .contact_preserving_refinement import ContactProblem
from .coupled_support_clearance import main


class ConstrainedPickupProblem(ContactProblem):
    description=__doc__

    def __init__(self,*args):
        super().__init__(*args)
        self.tracking_clearance=None
        if self.model.clip.get('native_tracking_clearance'):
            from .native_tracking_clearance import NativeTrackingClearance
            self.tracking_clearance=NativeTrackingClearance(self,self.model.clip['native_tracking_clearance'])

    def pair_controllable(self,a,b,i=None,u=0.):
        # Shared rigid motion cannot change the separation of two body parts.
        bodies=[int(self.m.geom_bodyid[g]) for g in [a,b]]
        return any(self.model.belongs(bodies[0],int(self.m.jnt_bodyid[j]))!=self.model.belongs(bodies[1],int(self.m.jnt_bodyid[j])) for j in self.joints)

    def scenario_contact_margin(self,a,b):
        return .00025

    def time_editable(self,i,u=0.):
        first=getattr(self,'edit_first_frame',0);last=getattr(self,'edit_last_frame',len(self.seed)-1)
        return (first<=i<=last and u<1.) or (u>0. and first<=i+1<=last)

    def nearby_pairs(self,Q,locations):
        # Lazy constraint generation: avoid thousands of inactive constraints
        # from geometry touched at unrelated times. Independent full-scene scans
        # after every round discover any newly active pairs before acceptance.
        candidates=sorted(self.pairs);selected=set()
        for i,u in locations:
            if u:self.dense_pose(Q,i,u)
            else:self.model.pose(Q[i],self.objects[i],self.names,collisions=False)
            for scenario in range(2 if self.tracking_clearance else 1):
                if scenario:previous=self.tracking_clearance.apply(i,u)
                for a,b in candidates:
                    if (a,b) in selected:continue
                    if not self.pair_controllable(a,b,i,u):continue
                    if scenario and not self.tracking_clearance.eligible(a,b,i,u):continue
                    if mj.mj_geomDistance(self.m,self.d,a,b,.025,None)<.025:selected.add((a,b))
                if scenario:self.tracking_clearance.restore(previous)
        return sorted(selected)

    def gap_rows(self,Q,locations,pairs,first,last,jacobian=False):
        values=[];rows=[];size=(last-first)*self.k
        for i,u in locations:
            if u:self.dense_pose(Q,i,u)
            else:self.model.pose(Q[i],self.objects[i],self.names,collisions=False)
            for a,b in pairs:
                if not self.pair_controllable(a,b,i,u):continue
                gap,grad=self.gap_gradient(a,b);margin=.00025
                if jacobian:
                    row=np.zeros(size)
                    if first<=i<last:row[(i-first)*self.k:(i-first+1)*self.k]+=(1-u)*grad
                    if u and first<=i+1<last:row[(i+1-first)*self.k:(i+2-first)*self.k]+=u*grad
                    rows.append(100*row)
                else:values.append(100*(gap-margin))
            if self.tracking_clearance:
                previous=self.tracking_clearance.apply(i,u)
                for a,b in pairs:
                    if not self.pair_controllable(a,b,i,u):continue
                    if not self.tracking_clearance.eligible(a,b,i,u):continue
                    gap,grad=self.gap_gradient(a,b)
                    if jacobian:
                        row=np.zeros(size)
                        if first<=i<last:row[(i-first)*self.k:(i-first+1)*self.k]+=(1-u)*grad
                        if u and first<=i+1<last:row[(i+1-first)*self.k:(i+2-first)*self.k]+=u*grad
                        rows.append(100*row)
                    else:values.append(100*(gap-self.scenario_contact_margin(a,b)))
                self.tracking_clearance.restore(previous)
            if not u:
                # A clear hand that never establishes opposing digit contacts
                # is not a grasp. Preserve required digit proximity while
                # projecting away penetration; dynamics must still validate it.
                for a,b in self.contact_pairs(i):
                    gap,grad=self.gap_gradient(a,b,distance_limit=10.)
                    if jacobian:
                        row=np.zeros(size)
                        if first<=i<last:row[(i-first)*self.k:(i-first+1)*self.k]=-100*grad
                        rows.append(row)
                    else:values.append(100*(.0015-gap))
                from .native_grasp_contacts import skew
                for point,normal,target,want,P,A in self.contact_frames(i):
                    if jacobian:
                        row=np.zeros(size)
                        if first<=i<last:row[(i-first)*self.k:(i-first+1)*self.k]=-want@skew(normal)@A
                        rows.append(row)
                    else:values.append(float(normal@want)-.7071067811865476)
        return np.array(rows).reshape(-1,size) if jacobian else np.array(values)

    def bad_intervals(self,Q):
        bad={};worst=0.
        actionable={};actionable_depth=0.;immutable=[]
        if not hasattr(self,'critical_locations'):self.critical_locations=set()
        for step in range((len(Q)-1)*8+1):
            i=min(step//8,len(Q)-2);u=step/8-i;self.dense_pose(Q,i,u);mj.mj_collision(self.m,self.d)
            for scenario in range(2 if self.tracking_clearance else 1):
                if scenario:
                    previous=self.tracking_clearance.apply(i,u);mj.mj_collision(self.m,self.d)
                for c in self.d.contact:
                    a,b=int(c.geom1),int(c.geom2)
                    if c.dist>=-1e-6 or 'robot' not in [self.model.kinds[a],self.model.kinds[b]]:continue
                    if scenario and c.dist>=self.scenario_contact_margin(a,b):continue
                    if scenario and not self.tracking_clearance.eligible(a,b,i,u):continue
                    self.pairs.add((a,b));worst=max(worst,float(-c.dist));bad[i]=max(bad.get(i,0.),float(-c.dist))
                    if self.time_editable(i,u) and self.pair_controllable(a,b,i,u):
                        actionable[i]=max(actionable.get(i,0.),float(-c.dist));actionable_depth=max(actionable_depth,float(-c.dist))
                    else:immutable.append(dict(frame=i,fraction=float(u),error_scenario_index=scenario,depth_m=float(-c.dist),bodies=[self.m.body(self.m.geom_bodyid[g]).name for g in [a,b]],geoms=[self.m.geom(g).name for g in [a,b]],requires_other_hierarchy_layer=True))
                    self.critical_locations.add((i,float(u)))
                if scenario:self.tracking_clearance.restore(previous)
        velocity=abs(np.diff(Q[:,self.indices],axis=0))*30
        for i,excess in enumerate((velocity-self.velocity_limit).max(axis=1)):
            if excess>.005:
                bad[i]=max(bad.get(i,0.),float(excess)*.001)
                if self.time_editable(i,.5):actionable[i]=max(actionable.get(i,0.),float(excess)*.001)
        self.actionable_bad=actionable;self.actionable_depth=actionable_depth;self.immutable_contacts=immutable
        return bad,worst

    def project_frame(self,Q,i):
        self.model.pose(Q[i],self.objects[i],self.names)
        for c in self.d.contact:
            a,b=int(c.geom1),int(c.geom2)
            if c.dist<.002 and 'robot' in [self.model.kinds[a],self.model.kinds[b]]:self.pairs.add((a,b))
        pairs=self.nearby_pairs(Q,[(i,0.)]);target=Q[i,self.indices].copy();weights=np.where(self.active_variables,np.where(self.fingers,.3,1.),10.)
        def make(v):
            T=Q.copy();T[i,self.indices]=v;return T
        constraint=dict(type='ineq',fun=lambda v:self.gap_rows(make(v),[(i,0.)],pairs,i,i+1),jac=lambda v:self.gap_rows(make(v),[(i,0.)],pairs,i,i+1,True))
        lo=np.maximum(self.low[i],target-.08);hi=np.minimum(self.high[i],target+.08)
        fit=minimize(lambda v:.5*np.sum(weights*(v-target)**2),target,jac=lambda v:weights*(v-target),
            method='SLSQP',bounds=Bounds(lo,hi),constraints=[constraint],options=dict(maxiter=35,ftol=1e-10))
        before=float(constraint['fun'](target).min(initial=1.));after=float(constraint['fun'](fit.x).min(initial=1.))
        accepted=after>=min(-1e-8,before)
        if accepted:Q[i,self.indices]=fit.x
        return dict(frame=i,converged=bool(fit.success),accepted=accepted,iterations=int(fit.nit),minimum_constraint=after)

    def project_window(self,Q,center,radius=4):
        from .sparse_window_projection import project
        return project(self,Q,center,radius)

    def project_pose_window(self,Q,center,radius=4):
        first=max(0,center-radius+1);last=min(len(Q),center+radius+1);n=last-first;target=Q[first:last,self.indices].copy();pairs=sorted(self.pairs)
        # Include endpoint-adjacent interpolation so a local fix cannot simply
        # move a collision outside the optimized window.
        locations=[(i,0.) for i in range(first,last)]
        locations +=[(i,u) for i in range(max(0,first-1),min(len(Q)-1,last)) for u in [.25,.5,.75]]
        locations +=[(i,u) for i,u in getattr(self,'critical_locations',set()) if max(0,first-1)<=i<min(len(Q)-1,last)]
        locations=sorted(set(locations))
        pairs=self.nearby_pairs(Q,locations)
        weights=np.tile(np.where(self.active_variables,np.where(self.fingers,.3,1.),10.),n);seed=target.ravel()
        D=kron(diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n)),eye(self.k)).toarray()
        scale=np.tile(self.velocity_limit/30,n-1)
        def make(v):
            T=Q.copy();T[first:last,self.indices]=v.reshape(n,self.k);return T
        def objective(v):
            step=v-seed;return .5*np.sum(weights*step**2)+.1*np.sum((D@v)**2)
        def gradient(v):return weights*(v-seed)+.2*D.T@(D@v)
        constraints=[dict(type='ineq',fun=lambda v:self.gap_rows(make(v),locations,pairs,first,last),
            jac=lambda v:self.gap_rows(make(v),locations,pairs,first,last,True)),LinearConstraint(D,-scale,scale)]
        edges=[]
        if first:
            A=np.zeros((self.k,len(seed)));A[:,:self.k]=np.eye(self.k)
            center=Q[first-1,self.indices];width=self.velocity_limit/30;edges.append((A,center-width,center+width))
        if last<len(Q):
            A=np.zeros((self.k,len(seed)));A[:,-self.k:]=np.eye(self.k)
            center=Q[last,self.indices];width=self.velocity_limit/30;edges.append((A,center-width,center+width))
        constraints +=[LinearConstraint(A,lo,hi) for A,lo,hi in edges]
        lo=np.maximum(self.low[first:last].ravel(),seed-.12);hi=np.minimum(self.high[first:last].ravel(),seed+.12)
        fit=minimize(objective,seed,jac=gradient,method='SLSQP',bounds=Bounds(lo,hi),
            constraints=constraints,options=dict(maxiter=35,ftol=1e-9))
        def violation(v):
            g=constraints[0]['fun'](v)/100
            rate=max(0.,float((abs(D@v)-scale).max(initial=0.)))
            for A,lo,hi in edges:rate=max(rate,float((lo-A@v).max(initial=0.)),float((A@v-hi).max(initial=0.)))
            return max(0.,float(-g.min(initial=1.))),rate
        before,after=violation(seed),violation(fit.x)
        accepted=after[0]<=before[0]+1e-8 and (after[0]<before[0]-1e-8 or after[1]<=before[1]+1e-8)
        if accepted:Q[first:last,self.indices]=fit.x.reshape(n,self.k)
        return dict(first=first,last=last,converged=bool(fit.success),accepted=accepted,before=before,after=after,iterations=int(fit.nit),message=str(fit.message))

    def solve(self):
        if self.plan_guess is None:return super().solve()
        # Dense Cartesian/contact initialization below supersedes the generic
        # per-frame soft fit and whole-clip temporal pass. Running both first
        # wastes work and can perturb an acquisition that is about to be refit.
        history=[dict(initialization_path='Dense grasp targets followed directly by constrained full-trajectory projection; independent final audits unchanged')]
        return self.global_refine(self.seed.copy(),history),history

    def global_refine(self,Q,history):
        self.add_dense(Q)
        Q=self.initialize_trajectory(Q,history)
        self.add_dense(Q)
        Q=self.initialize_trajectory(Q,history)
        from .coherent_pickup_placement import refine
        Q,self.placement_attempt=refine(self,Q,history)
        self.add_collisions(Q)
        for i in range(len(Q)):
            row=self.project_frame(Q,i)
            if i%30==0:print('HARD_FRAME_PROJECTION',i,len(Q),row,flush=True)
        return self.refine_windows(Q,history)

    def refine_windows(self,Q,history):
        def merit(T,depth):
            excess=np.maximum(abs(np.diff(T[:,self.indices],axis=0))*30-self.velocity_limit,0.)
            return depth,float(sum(self.actionable_bad.values())),float(excess.max(initial=0.)),float(excess.sum())
        best=Q.copy();best_score=(float('inf'),)*4;stalled=0;window_level=0;previous_primary=None
        for outer in range(getattr(self,'window_pass_limit',12)):
            all_bad,all_depth=self.bad_intervals(Q);bad,depth=self.actionable_bad,self.actionable_depth
            score=merit(Q,depth)
            primary=score[0] if score[0]>1e-6 else score[2]
            if previous_primary is not None and previous_primary>1e-8 and primary>.8*previous_primary:window_level=min(2,window_level+1)
            previous_primary=primary
            if score<best_score:best,best_score,stalled=Q.copy(),score,0
            else:stalled+=1
            print('HARD_WINDOW_SCAN',outer,'actionable_intervals',len(bad),'actionable_depth_m',depth,'all_intervals',len(all_bad),'all_depth_m',all_depth,flush=True)
            if not bad:
                if self.immutable_contacts:history.append(dict(unresolved_immutable_contacts=self.immutable_contacts,reason='Chosen joints cannot change these contacts; route to support/placement or geometry audit.'))
                break
            # Broaden a stalled local repair rather than repeatedly solving the
            # same short window with incompatible fixed neighboring poses.
            radius=min(12,4*(2**max(window_level,min(stalled,2))))
            if stalled>=3:break
            # Do not repeatedly concentrate all work on one frame. Select
            # disjoint offending windows in descending violation order.
            centers=[]
            for i in sorted(bad,key=bad.get,reverse=True):
                if all(abs(i-j)>2*radius-2 for j in centers):centers.append(i)
                if len(centers)>=(8 if radius==4 else 4):break
            rows=[]
            for i in centers:
                rows.append(self.project_window(Q,i,radius))
                if hasattr(self,'output_dir'):
                    file=self.output_dir/'window_checkpoint.npz';temp=file.with_name('window_checkpoint.tmp.npz')
                    np.savez(temp,time=self.clock,qpos=Q,object_pose_wxyz=self.objects,joint_names=np.array(self.names));temp.replace(file)
                    receipt=dict(optimizer_complete=False,valid_snapshot_export=True,state_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),round=outer,window_center=i,
                                 reference_metadata=self.model.clip,coherent_root_placement=getattr(self,'placement_attempt',None),last_window_result=rows[-1],training_gate_passed=False)
                    target=self.output_dir/'window_checkpoint.json';pending=target.with_suffix('.tmp');pending.write_text(json.dumps(receipt,indent=2));pending.replace(target)
            history.append(dict(hard_window_round=outer,window_radius=radius,maximum_depth_m=depth,bad_intervals=len(bad),windows=rows))
        self.bad_intervals(Q)
        if merit(Q,self.actionable_depth)>best_score:Q=best
        return Q


if __name__=='__main__':main(ConstrainedPickupProblem)
