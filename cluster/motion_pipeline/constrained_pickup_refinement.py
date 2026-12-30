"""Minimal trajectory projection with explicit geometric clearance constraints.

Keep the root/lower body fixed. Use overlapping local windows only where a
collision or rate violation remains. Candidate acceptance is always determined
by a separate full 240-Hz audit, never optimizer convergence alone.
"""
import numpy as np
import mujoco as mj
from scipy.optimize import minimize,Bounds,LinearConstraint
from scipy.sparse import diags,kron,eye
from .contact_preserving_refinement import ContactProblem
from .coupled_support_clearance import main


class ConstrainedPickupProblem(ContactProblem):
    description=__doc__

    def gap_rows(self,Q,locations,pairs,first,last,jacobian=False):
        values=[];rows=[];size=(last-first)*self.k
        for i,u in locations:
            if u:self.dense_pose(Q,i,u)
            else:self.model.pose(Q[i],self.objects[i],self.names,collisions=False)
            for a,b in pairs:
                gap,grad=self.gap_gradient(a,b);margin=.00025
                if jacobian:
                    row=np.zeros(size)
                    if first<=i<last:row[(i-first)*self.k:(i-first+1)*self.k]+=(1-u)*grad
                    if u and first<=i+1<last:row[(i+1-first)*self.k:(i+2-first)*self.k]+=u*grad
                    rows.append(100*row)
                else:values.append(100*(gap-margin))
        return np.array(rows) if jacobian else np.array(values)

    def bad_intervals(self,Q):
        bad={};worst=0.
        for step in range((len(Q)-1)*8+1):
            i=min(step//8,len(Q)-2);u=step/8-i;self.dense_pose(Q,i,u);mj.mj_collision(self.m,self.d)
            for c in self.d.contact:
                a,b=int(c.geom1),int(c.geom2)
                if c.dist>=-1e-6 or 'robot' not in [self.model.kinds[a],self.model.kinds[b]]:continue
                self.pairs.add((a,b));worst=max(worst,float(-c.dist));bad[i]=max(bad.get(i,0.),float(-c.dist))
        velocity=abs(np.diff(Q[:,self.indices],axis=0))*30
        for i,excess in enumerate((velocity-self.velocity_limit).max(axis=1)):
            if excess>.005:bad[i]=max(bad.get(i,0.),float(excess)*.001)
        return bad,worst

    def project_frame(self,Q,i):
        self.model.pose(Q[i],self.objects[i],self.names)
        for c in self.d.contact:
            a,b=int(c.geom1),int(c.geom2)
            if c.dist<.002 and 'robot' in [self.model.kinds[a],self.model.kinds[b]]:self.pairs.add((a,b))
        pairs=sorted(self.pairs);target=Q[i,self.indices].copy();weights=np.where(self.fingers,.3,1.)
        def make(v):
            T=Q.copy();T[i,self.indices]=v;return T
        constraint=dict(type='ineq',fun=lambda v:self.gap_rows(make(v),[(i,0.)],pairs,i,i+1),jac=lambda v:self.gap_rows(make(v),[(i,0.)],pairs,i,i+1,True))
        fit=minimize(lambda v:.5*np.sum(weights*(v-target)**2),target,jac=lambda v:weights*(v-target),
            method='SLSQP',bounds=Bounds(self.low[i],self.high[i]),constraints=[constraint],options=dict(maxiter=45,ftol=1e-10))
        Q[i,self.indices]=fit.x
        return dict(frame=i,converged=bool(fit.success),iterations=int(fit.nit),minimum_constraint=float(constraint['fun'](fit.x).min(initial=1.)))

    def project_window(self,Q,center):
        first=max(0,center-3);last=min(len(Q),center+5);n=last-first;target=Q[first:last,self.indices].copy();pairs=sorted(self.pairs)
        # Include endpoint-adjacent interpolation so a local fix cannot simply
        # move a collision outside the optimized window.
        locations=[(i,0.) for i in range(first,last)]
        locations +=[(i,u) for i in range(max(0,first-1),min(len(Q)-1,last)) for u in [.25,.5,.75]]
        weights=np.tile(np.where(self.fingers,.3,1.),n);seed=target.ravel()
        D=kron(diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n)),eye(self.k)).toarray()
        scale=np.tile(self.velocity_limit/30,n-1)
        def make(v):
            T=Q.copy();T[first:last,self.indices]=v.reshape(n,self.k);return T
        def objective(v):
            step=v-seed;return .5*np.sum(weights*step**2)+.1*np.sum((D@v)**2)
        def gradient(v):return weights*(v-seed)+.2*D.T@(D@v)
        constraints=[dict(type='ineq',fun=lambda v:self.gap_rows(make(v),locations,pairs,first,last),
            jac=lambda v:self.gap_rows(make(v),locations,pairs,first,last,True)),LinearConstraint(D,-scale,scale)]
        fit=minimize(objective,seed,jac=gradient,method='SLSQP',bounds=Bounds(self.low[first:last].ravel(),self.high[first:last].ravel()),
            constraints=constraints,options=dict(maxiter=55,ftol=1e-9))
        # Never accept an unconverged step solely on its optimizer status; the
        # independent rescan below determines whether it made geometric progress.
        Q[first:last,self.indices]=fit.x.reshape(n,self.k)
        return dict(first=first,last=last,converged=bool(fit.success),iterations=int(fit.nit),message=str(fit.message))

    def global_refine(self,Q,history):
        Q=self.initialize_trajectory(Q,history);self.add_collisions(Q)
        for i in range(len(Q)):
            row=self.project_frame(Q,i)
            if i%30==0:print('HARD_FRAME_PROJECTION',i,len(Q),row,flush=True)
        for outer in range(24):
            bad,depth=self.bad_intervals(Q)
            print('HARD_WINDOW_SCAN',outer,'bad_intervals',len(bad),'maximum_depth_m',depth,flush=True)
            if not bad:break
            # Do not repeatedly concentrate all work on one frame. Select
            # disjoint offending windows in descending violation order.
            centers=[]
            for i in sorted(bad,key=bad.get,reverse=True):
                if all(abs(i-j)>6 for j in centers):centers.append(i)
                if len(centers)>=8:break
            rows=[self.project_window(Q,i) for i in centers];history.append(dict(hard_window_round=outer,maximum_depth_m=depth,bad_intervals=len(bad),windows=rows))
        return Q


if __name__=='__main__':main(ConstrainedPickupProblem)
