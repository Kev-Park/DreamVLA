"""Recover near-surface frames with constrained, smooth IK on a verified seed.

Re-evaluate distances and normals in the registered scene. Take small steps
toward the reference and the nearest surface for hands that were already
near the object. A local separating plane supplements each failed collision
test. Only keep a proposal after testing all intervening 240 Hz samples.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor,cho_solve
from polish_contact_path import ArmPolish
from window_contact_ik import metric,intervals


def projection(H,rhs,planes):
    # Minimum of the positive definite quadratic subject to A x >= b,
    # solving its small nonnegative dual in contact space.
    fact=cho_factor(H,check_finite=False)
    y=cho_solve(fact,rhs,check_finite=False)
    if not planes:
        return y
    A=np.stack([v[0] for v in planes])
    b=np.array([v[1] for v in planes])
    J=cho_solve(fact,A.T,check_finite=False)
    G=A@J
    b-=A@y
    def fn(u):
        w=G@u
        return .5*(u@w)-b@u,w-b
    result=minimize(fn,np.zeros(len(b)),jac=True,method='L-BFGS-B',bounds=[(0.,None)]*len(b),
                    options=dict(maxiter=80,ftol=1e-13,gtol=1e-9))
    return y+J@result.x


class ContactRecovery(ArmPolish):
    def geometry(self):
        self.hand={'left':[],'right':[]}
        self.obj=[]
        for j in range(self.m.ngeom):
            if not (self.m.geom_contype[j] or self.m.geom_conaffinity[j]):
                continue
            if self.kinds[j]=='object':
                self.obj.append(j)
            body=self.m.body(self.m.geom_bodyid[j]).name
            for side in self.hand:
                if body.startswith(side+'_') and ('hand' in body or 'wrist_yaw' in body):
                    self.hand[side].append(j)
        self.obj=np.array(self.obj)
        assert len(self.obj) and all(self.hand.values())

    def distance(self,side):
        hand=np.asarray(self.hand[side])
        delta=self.d.geom_xpos[hand,None,:]-self.d.geom_xpos[self.obj,:]
        bounds=np.linalg.norm(delta,axis=2)-self.m.geom_rbound[hand,None]-self.m.geom_rbound[self.obj]
        best=1.
        pts=np.empty(6)
        choice=None
        for index in np.argsort(bounds.ravel()):
            if bounds.flat[index]>best:
                break
            i,j=divmod(int(index),len(self.obj))
            gap=self.mj.mj_geomDistance(self.m,self.d,hand[i],self.obj[j],1.,pts)
            if gap<best:
                best=gap
                choice=(int(hand[i]),pts[:3].copy(),pts[3:].copy())
        return best,choice

    def patch(self,x,side,contact,first,end):
        # Use a pose, velocity, acceleration and jerk metric for the delta.
        ids=self.arm_ids(side)
        cols=self.m.jnt_qposadr[ids]
        self.dofs=self.m.jnt_dofadr[ids]
        self.lower=False
        lo,hi=self.m.jnt_range[ids].T
        a,b=max(0,first-3),min(self.N,end+3)
        k=len(ids)
        sl=slice((first-a)*k,(end-a)*k)
        n=(end-first)*k
        base=metric(b-a,[.20,.20,.16,.16,.11,.11,.11])
        # Penalize a fraction of absolute jerk as well as correction jerk.
        # This gives already edited intervals an incentive to remove sharp
        # changes inherited from the parent. Outside the edit keep q exact.
        D=np.diff(np.eye(b-a),n=3,axis=0)
        jerk=np.kron(D.T@D,np.eye(k))*.060
        original_pose=self.parent[a:b,cols].ravel()
        orig=x[first:end,cols].copy()
        before=(x[a:b,cols]-self.parent[a:b,cols]).ravel()
        H=base[sl,sl].toarray()+jerk[sl,sl]
        g=-(base@before+jerk@(original_pose+before))[sl]
        # Regularize toward the current supported solution as well.
        H+=np.eye(n)*.025
        current=[]
        for i in range(first,end):
            if not contact[i]:
                continue
            self.pose(x,i,0)
            gap,pair=self.distance(side)
            if pair is None or gap<.002 or gap>.19:
                continue
            geom,h,obj=pair
            J=self.point_jac(int(self.m.geom_bodyid[geom]),h)
            direction=(obj-h)/max(1.e-10,np.linalg.norm(obj-h))
            grad=direction@J
            p=slice((i-first)*k,(i-first+1)*k)
            H[p,p]+=3.*np.outer(grad,grad)
            g[p]+=3.*grad*min(.036,gap-.002)
            current.append((i,gap))
        edited=abs(orig-self.parent[first:end,cols]).max(axis=1)>1e-6
        if not current and not edited.any():
            return False
        end_sample=min(end*8,(self.N-1)*8+1)
        steps=range((first-1)*8+1,end_sample)
        planes=[]
        low=np.maximum(lo-orig,-.145).ravel()
        high=np.minimum(hi-orig,.145).ravel()
        if not current:
            low[np.repeat(~edited,k)]=high[np.repeat(~edited,k)]=0.
        # Keep a stationary link at its limit when it cannot move farther.
        def candidate(update):
            x[first:end,cols]=orig+update.reshape(-1,k)
        def score():
            after=(x[a:b,cols]-self.parent[a:b,cols]).ravel()
            pose=original_pose+after
            total=after@(base@after)+pose@(jerk@pose)
            for i,_ in current:
                self.pose(x,i,0)
                total+=3.*max(0.,self.distance(side)[0]-.002)**2
            return total
        old_score=score()
        for it in range(10):
            step=projection(H,g,planes)
            assert np.all(np.isfinite(step))
            step=np.clip(step,low,high)
            if it>=7:
                step*=.5**(it-6)
            if np.max(abs(step))<1e-6:
                break
            candidate(step)
            # Add failed plane constraints, including interactions with
            # the alternate hand and all registered room geometry.
            pending={}
            for stride in (4,1):
                for s in steps:
                    if (stride==4 and s%4) or (stride==1 and not s%4):
                        continue
                    i,j=divmod(s,8)
                    self.pose(x,i,j/8)
                    for (u,v),(depth,p,N) in self.contacts().items():
                        key=(i,int(self.m.geom_bodyid[u]),int(self.m.geom_bodyid[v]))
                        if key in pending and pending[key][0]>=depth:
                            continue
                        J=N@(self.point_jac(key[2],p)-self.point_jac(key[1],p))
                        row=np.zeros((end-first,k))
                        for t,w in [(i,1-j/8),(i+1,j/8)]:
                            if first<=t<end:
                                row[t-first]=J*w
                        row=row.ravel()
                        # Do not exclude the previously feasible configuration.
                        pending[key]=(depth,row,min(0.,row@step+depth+.00025))
                if pending:
                    break
            if not pending:
                if score()<old_score:
                    return True
                break
            planes.extend((r,val) for _,r,val in sorted(pending.values(),key=lambda p:-p[0])[:42])
        x[first:end,cols]=orig
        return False

    def recover(self,seed,log,active):
        self.geometry()
        x=seed.copy()
        assert not self.scan(x,8),'Contact recovery requires a clean seed'
        diagnostics={}
        for side in ('left','right'):
            def gaps(y):
                values=[]
                for i in range(self.N):
                    self.pose(y,i,0)
                    values.append(self.distance(side)[0])
                return np.asarray(values)
            raw=gaps(self.parent)
            contact=(raw<=.010) & (side in active)
            # Do not pull an incidental collision of the unused hand toward
            # the bottle. Still minimize the displacement of that arm.
            changed=np.max(abs(seed[:,self.m.jnt_qposadr[self.arm_ids(side)]]-
                               self.parent[:,self.m.jnt_qposadr[self.arm_ids(side)]]),axis=1)>.002
            start=gaps(x)
            count=0
            groups=intervals(np.flatnonzero(contact|changed),self.N,12)
            for epoch in range(3):
                for a,b in groups:
                    for i in range(a+12-epoch*5,b+9,22):
                        first=max(a,i-17)
                        end=min(b,i+18)
                        if first<end and first>=1:
                            count+=int(self.patch(x,side,contact,first,end))
            stop=gaps(x)
            diagnostics[side]=dict(patches=count,task_hand=side in active,reference_near=int(sum(contact)),
                seed_near=int(sum(contact&(start<=.01))),repaired_near=int(sum(contact&(stop<=.01))),
                reference_gap_m=raw.tolist(),seed_gap_m=start.tolist(),candidate_gap_m=stop.tolist())
            print('PROXIMITY',side,count,int(sum(contact)),int(sum(contact&(start<=.01))),int(sum(contact&(stop<=.01))),flush=True)
        hits=self.scan(x,8)
        assert not hits and np.array_equal(x[:,:22],seed[:,:22])
        log.update(contact_recovery=diagnostics,final_240hz=self.stats(hits),residual=self.stats(hits),
                   residual_frames=[],remaining_240hz_frames=[])
        return x,log
