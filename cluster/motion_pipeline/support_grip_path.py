"""Fit a registered grip while preserving the recipient's planted foot poses.

Use after a documented arm/waist-only failure. All solver variables are robot
coordinates. The independent prop and source clock are immutable. Preserve the
first and last samples. Select load-bearing intervals from replay and visual
review, not from absolute task time or proximity alone.
"""
import mujoco as mj
import numpy as np
from scipy import sparse as sp
import osqp
from scipy.spatial.transform import Rotation

from .refit_contact_transition import intervals, arm
from .prepare_load_transfer import pulse


def support_bounds(base, hard, rate, editable):
    """Intersect spatial, temporal and both boundary constraints."""
    lo,hi=hard
    lo,hi=lo.copy(),hi.copy()
    lo[~editable]=base[~editable]
    hi[~editable]=base[~editable]
    for i in range(len(base)-2,-1,-1):
        lo[i]=np.maximum(lo[i],lo[i+1]-rate)
        hi[i]=np.minimum(hi[i],hi[i+1]+rate)
    for i in range(1,len(base)):
        lo[i]=np.maximum(lo[i],lo[i-1]-rate)
        hi[i]=np.minimum(hi[i],hi[i-1]+rate)
    if (lo>hi+2.e-6).any():
        raise ValueError("Infeasible support and rate constraints")
    return np.minimum(lo,hi),hi


def project(q,lo,hi,rate):
    y=np.clip(q,lo,hi)
    if np.all(np.abs(np.diff(y,axis=0))<=rate+1.e-10):
        return y
    for i in range(1,len(y)):
        y[i]=np.clip(y[i],np.maximum(lo[i],y[i-1]-rate),np.minimum(hi[i],y[i-1]+rate))
    return y


def bound_step(H,rhs,D,lo,hi,x,rate,scale):
    """Enforce the entire rate polytope in the linearized step.

    Independent clipping of saturated increments can invalidate the support
    Jacobian even when the projected motion itself respects the rate limit.
    Solve in comparable translation and angle units for numerical stability.
    """
    s=scale.diagonal().reshape(x.shape)
    inv=sp.diags(1./scale.diagonal())
    speed=np.diff(x,axis=0)
    A=sp.vstack([sp.eye(x.size),D],format="csc")
    L=np.r_[(lo*s).ravel(),((-rate-speed)*s[1:]).ravel()]
    U=np.r_[(hi*s).ravel(),((rate-speed)*s[1:]).ravel()]
    qp=osqp.OSQP()
    qp.setup(P=sp.triu(inv@H@inv,format="csc"), q=-inv@rhs, A=A, l=L, u=U,
             eps_abs=1.e-5,eps_rel=1.e-5,max_iter=550,polishing=True,verbose=False)
    result=qp.solve()
    if result.info.status_val not in (1,2,7) or result.info.prim_res>.002:
        raise RuntimeError((result.info.status,result.info.prim_res,result.info.dual_res))
    return (inv@result.x).reshape(x.shape)


class ContactWindow:
    def __init__(self,model,t,Q,O,names,arm_seed,spec):
        self.model,self.t,self.O,self.names=model,t,O,names
        self.m,self.d=model.m,model.d
        self.dof=self.m.jnt_dofadr[[self.m.joint(n).id for n in names[:29]]]
        self.idx=np.r_[0,1,2,7:36]
        self.foot=list(model.ankles.values())
        self.wrist=[self.m.body(s+"_wrist_yaw_link").id for s in model.clip["active_hands"]]
        assert len(self.foot)==len(self.wrist)==2
        self.bodies=self.foot+self.wrist
        self.ankle=[]
        for x,y in zip(Q,O):
            self.model.pose(x,y,self.names,collisions=False)
            self.ankle.append((self.d.xpos[self.foot].copy(),
                               self.d.xmat[self.foot].reshape(-1,3,3).copy()))
        self.n=len(t)
        np.testing.assert_allclose(np.diff(t),1./30.,atol=2.e-6)
        self.k=32
        self.N=self.n*self.k
        self.window=pulse(t,*spec["apply_s"])
        self.hold=pulse(t,*spec["support"]["require_s"])
        self.base=Q[:,self.idx].copy()
        self.prior=self.base.copy()
        a=[j for j,n in enumerate(names[:29]) if arm(n)]
        self.prior[:,3+np.array(a)]+=self.window[:,None]*(arm_seed[:,a]-Q[:,7+np.array(a)])
        # Same bounded translation and velocity contract as SupportedCarryProblem.
        joints=[self.m.joint(n).id for n in names[:29]]
        hard=[np.c_[Q[:,:3]+d,np.tile(self.m.jnt_range[joints,j],(self.n,1))]
              for j,d in enumerate(([-.08,-.08,-.06],[.08,.08,.04]))]
        self.rate=np.r_[np.full(3,.3),np.full(29,7.2)]/30
        self.lo,self.hi=support_bounds(self.base,hard,self.rate,self.window>0.)
        self.diffs=intervals(self.n,self.k)
        scale=np.r_[np.full(3,8.),np.ones(29)]
        self.scale=sp.diags(np.tile(scale,self.n))
        self.reg=np.tile(np.r_[[14.,14.,16.],np.full(12,1.8),np.full(3,1.),np.full(14,.6)],self.n)
        self.trust=np.r_[[.019,.019,.014],np.full(29,.14)]
        self.distance_pairs={}

    def gap_rows(self,j,free):
        m,d=self.m,self.d
        candidates=self.distance_pairs.setdefault(j,set())
        for c in d.contact:
            a,b=int(c.geom1),int(c.geom2)
            if not self.model.enabled(a) or not self.model.enabled(b):
                continue
            ka,kb=self.model.kinds[a],self.model.kinds[b]
            if "robot" not in (ka,kb):
                continue
            na,nb=[m.body(m.geom_bodyid[g]).name for g in [a,b]]
            if "room" in (ka,kb) and "ankle" in na+nb:
                continue
            def hand(n):
                return "hand" in n or "wrist_yaw" in n
            if "object" in (ka,kb) and (hand(na) or hand(nb)) and not free:
                continue
            if hand(na) and hand(nb) and na.split("_")[0]==nb.split("_")[0]:
                continue
            candidates.add((a,b))
        for a,b in candidates:
            witness=np.zeros(6)
            dist=mj.mj_geomDistance(m,d,a,b,.01,witness)
            pad=.003 if free and "object" in (self.model.kinds[a],self.model.kinds[b]) else .0015
            if dist>=pad:
                continue
            direction=witness[3:]-witness[:3]
            if np.linalg.norm(direction)<1.e-10:
                continue
            direction*=(-1 if dist<0 else 1)/np.linalg.norm(direction)
            row=np.zeros(self.k)
            for sign,g,u in [(-1.,a,0),(1.,b,3)]:
                if self.model.kinds[g]!="robot":
                    continue
                J=np.zeros((3,m.nv))
                mj.mj_jac(m,d,J,None,witness[u:u+3],m.geom_bodyid[g])
                row[:3]+=sign*direction@self.model.R.T
                row[3:]+=sign*direction@J[:,self.dof]
            if np.linalg.norm(row)>.0001:
                yield row,pad-dist

    def spatial(self,q,targets,rotation,dense,importance):
        F=self.model.R
        h=np.zeros((self.n,self.k,self.k))
        g=np.zeros((self.n,self.k))
        pos_error=np.zeros((self.n,4))
        rot_error=pos_error.copy()
        worst=0.
        for i in range(self.n):
            self.model.pose(q[i],self.O[i],self.names,collisions=dense)
            J=np.zeros((4,2,3,self.m.nv))
            rhs=np.zeros((4,2,3))
            fkP,fkR=self.ankle[i]
            p=np.vstack([fkP,(targets[i]-self.model.t)@F])
            R=np.concatenate([fkR,F.T@rotation[i]])
            for j,b in enumerate(self.bodies):
                mj.mj_jacBody(self.m,self.d,J[j,0],J[j,1],b)
            rhs[:,0]=p-self.d.xpos[self.bodies]
            rhs[:,1]=Rotation.from_matrix(R@self.d.xmat[self.bodies].reshape(4,3,3).transpose(0,2,1)).as_rotvec()
            pos_error[i]=np.linalg.norm(rhs[:,0],axis=1)
            rot_error[i]=np.linalg.norm(rhs[:,1],axis=1)
            A=np.zeros((4,2,3,self.k))
            A[:,0,:,:3]=F.T
            A[:,:,:,3:]=J[:,:,:,self.dof]
            w=importance[i]*np.array([1.,.12])
            weights=w[:,:,None]
            mat=(A*weights[:,:,:,None]).reshape(-1,self.k)
            h[i]=mat.T@mat
            g[i]=mat.T@(rhs*weights).ravel()
            if dense and self.window[i]>0:
                for row,need in self.gap_rows(i,self.hold[i]<.01):
                    h[i]+=np.outer(row,row)*1.44
                    g[i]+=need*row*1.44
                    worst=max(worst,need)
        H=sp.bsr_matrix((h,np.arange(self.n),np.arange(self.n+1)),shape=(self.N,self.N)).tocsc()
        return H,g.ravel(),pos_error,rot_error,worst

    def solve(self,source,targets,orientation):
        q=source.copy()
        x=project(self.prior,self.lo,self.hi,self.rate)
        hist=[]
        D=self.diffs[0]
        boundary=self.window==0
        for it in range(32):
            q[:,self.idx]=x
            high=min(1.,.24+.12*it,max(.035,(32-it)/12.))
            w=.035+(.96-.035)*self.hold
            coeff=np.stack([np.ones(self.n),np.ones(self.n),w,w],axis=1)[:,:,None]
            H,rhs,pe,oe,gap=self.spatial(q,targets,orientation,it>=3,coeff)
            alpha=max(.14,1.-it/24.)
            smooth=sp.vstack([D*.004,self.diffs[1]*.051,self.diffs[2]*.095],format="csr")@self.scale
            prior=self.reg**2*1.e-6
            S=smooth.T@smooth*alpha**2
            rhs-=S@x.ravel()+prior*(x-self.prior).ravel()
            damping=max(.003,.017*alpha)
            H=H+S+sp.diags(prior+(self.scale.diagonal()*damping)**2)
            lo=np.maximum(self.lo-x,-self.trust*high)
            hi=np.minimum(self.hi-x,self.trust*high)
            dx=bound_step(H,rhs,D,lo,hi,x,self.rate,self.scale)
            y=project(x+np.clip(dx,lo,hi),self.lo,self.hi,self.rate)
            y[boundary]=self.base[boundary]
            record=dict(iteration=it,peak_foot_m=float(pe[:,:2].max()),
              peak_wrist_m=float(pe[self.hold>.99,2:].max()),peak_angle_rad=float(oe[self.hold>.99,2:].max()),
              clearance_deficit_m=float(gap),peak_body_update_rad=float(abs(y[:,3:]-x[:,3:]).max()),
              peak_root_edit_m=float(np.linalg.norm(y[:,:3]-self.base[:,:3],axis=1).max()))
            hist.append(record)
            if it%4==0 or it==31:
                print("SUPPORT_WINDOW",record,flush=True)
            x=y
        q[:,self.idx]=x
        return q,hist


def support_fit(model,t,q,obj,names,desired,source_arm,spec):
    from .replay_registered_grip import blend_rot
    from .refit_contact_transition import ends
    support=spec["support"]
    if not support.get("arm_failure_evidence"):
        raise ValueError("An attributed unsuccessful arm fit is required")
    w=pulse(t,*spec["apply_s"])
    prior=ends(model,q,obj,names,model.clip["active_hands"])
    xyz=prior[0]+w[:,None,None]*(desired[0]-prior[0])
    ori=blend_rot(prior[1],desired[1],w)
    opt=ContactWindow(model,t,q,obj,names,source_arm,spec)
    out,steps=opt.solve(q,xyz,ori)
    p,_=ends(model,out,obj,names,model.clip["active_hands"])
    return out,steps,np.linalg.norm(p-xyz,axis=-1),xyz,ori
