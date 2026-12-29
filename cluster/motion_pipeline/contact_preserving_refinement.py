"""Preserve planted support while correcting active-arm/digit contact and rates.

Geometric contact evidence is not a force certificate. Root, waist, legs and
inactive arms remain exactly equal to the preceding support candidate.
"""
import numpy as np
import mujoco as mj
from scipy.sparse import diags,kron
from scipy.spatial.transform import Rotation
from .coupled_support_clearance import Problem,main
from .repair_reference_support import wrists


class ContactProblem(Problem):
    compare_seed=True
    rate_metadata=dict(body_velocity_rad_s=7.2,finger_velocity_rad_s=2.6,body_acceleration_rad_s2=220.,finger_acceleration_rad_s2=80.,hard_constraints=False)
    description='Task-arm/finger contact-preserving trajectory refinement, fixed preceding root/waist/legs/inactive arm, calibrated native frames, positive clearance and stronger per-actuator rate penalties. No dynamic certificate.'

    def __init__(self,model,parent,seed,objects,names,targets):
        super().__init__(model,parent,seed,objects,names,targets)
        selected=[i for i,n in enumerate(names) if any(n.startswith(s+'_') for s in model.clip['active_hands']) and any(p in n for p in ['shoulder','elbow','wrist','_hand_'])]
        self.indices=7+np.array(selected);self.k=len(selected)
        self.joints=np.array([self.m.joint(names[i]).id for i in selected]);self.dofs=self.m.jnt_dofadr[self.joints]
        self.low=np.tile(self.m.jnt_range[self.joints,0],(len(seed),1));self.high=np.tile(self.m.jnt_range[self.joints,1],(len(seed),1))
        self.fingers=np.array(['_hand_' in names[i] for i in selected])
        self.reg=np.array([.003 if '_hand_' in names[i] else .04 if 'shoulder' in names[i] else .015 if 'elbow' in names[i] else .006 for i in selected])
        self.targets=wrists(model,seed,objects,names)
        self.anchor={};self.features={};self.temporal=[];self.derivatives=[]
        for order,amount in [(1,.02),(2,.06),(3,.12)]:
            coeff=np.diff(np.eye(order+1),n=order,axis=0)[0]
            D=kron(diags(coeff,np.arange(order+1),shape=(len(seed)-order,len(seed))),diags(np.ones(self.k)),format='csr')
            self.temporal.append((D*amount,order))
            if order<3:self.derivatives.append(D*30**order)
        self.velocity_limit=np.where(self.fingers,2.6,7.2)
        self.acceleration_limit=np.where(self.fingers,80.,220.)
        self.rate_weights=[.2,.001]

    def spatial(self,body,point=None):
        P,A=np.zeros((2,3,self.m.nv))
        if point is None:mj.mj_jacBody(self.m,self.d,P,A,body)
        else:mj.mj_jac(self.m,self.d,P,A,point,body)
        return P[:,self.dofs],A[:,self.dofs]

    def add_dense(self,Q):
        first,last=self.model.clip['contact_interval'];self.features={}
        for i in range(first,last+1):
            self.model.pose(Q[i],self.objects[i],self.names,collisions=False)
            pairs=[]
            for side in self.model.clip['active_hands']:
                for digit in ['thumb','index','middle']:
                    g=self.model.gaps(self.model.hands[side][digit])
                    if g['pair'] is None:raise ValueError('No object evidence for required digit contact')
                    pairs.append(tuple(self.m.geom(name).id for name in g['pair']))
            self.features[i]=pairs
        return super().add_dense(Q)

    def gap_gradient(self,ga,gb):
        points=np.zeros(6);gap=mj.mj_geomDistance(self.m,self.d,ga,gb,.35,points)
        grad=np.zeros(self.k)
        if abs(gap)>1e-9:
            n=(points[3:]-points[:3])/gap
            if n@(self.d.geom_xpos[gb]-self.d.geom_xpos[ga])<0:n=-n
            Pa,_=self.spatial(int(self.m.geom_bodyid[ga]),points[:3]);Pb,_=self.spatial(int(self.m.geom_bodyid[gb]),points[3:]);grad=n@(Pb-Pa)
        return gap,grad

    def value(self,v,i,jacobian=False):
        self.pose(v,i);rows=[];jac=[]
        for side in self.model.clip['active_hands']:
            b=self.m.body(side+'_wrist_yaw_link').id;p,B=self.targets[side][i];P,A=self.spatial(b)
            rows.extend([2*(p-self.d.xpos[b]),.2*Rotation.from_matrix(B@self.d.xmat[b].reshape(3,3).T).as_rotvec()]);jac.extend([-2*P,-.2*A])
        rows.append(self.reg*(v-self.seed[i,self.indices]));jac.append(np.diag(self.reg))
        for ga,gb in sorted(self.pairs):
            gap,grad=self.gap_gradient(ga,gb);margin=self.margin(ga,gb)
            rows.append(np.array([100*min(0.,gap-margin)]));jac.append((100*grad if gap<margin else np.zeros(self.k))[None,:])
        for ga,gb in self.features.get(i,[]):
            gap,grad=self.gap_gradient(ga,gb)
            rows.append(np.array([65*max(0.,gap-.001)]));jac.append((65*grad if gap>.001 else np.zeros(self.k))[None,:])
        return np.vstack(jac) if jacobian else np.concatenate(rows)


if __name__=='__main__':main(ContactProblem)
