"""Synthesize object-relative DreamControl grips independently of human fingers.

Inputs are frozen scene, calibrated object and audited robot kinematics. Only
the hands and required arm chains are optimized. No simulated time steps.
"""
import argparse
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from .kinematic import moving_frames
from .spec import digest


def read(f):
    return json.loads(f.read_text())


def unit(v):
    length=np.linalg.norm(v)
    if length < 1e-8:
        raise ValueError('Degenerate grasp axis')
    return v/length


def turn(axis,theta):
    return Rot.from_rotvec(axis*theta).as_matrix()


def driver():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source_audit',type=Path)
    p.add_argument('association',type=Path)
    p.add_argument('video',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--probe',action='store_true',required=True)
    a=p.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import review_world_motion as rw
    audit=read(a.source_audit)
    paths=[Path(k) for k in audit['input_sha256']]
    for f in paths:
        if digest(f)!=audit['input_sha256'][str(f)]:
            raise ValueError(f'Changed source {f}')
    parent,=[f.parent for f in paths if f.name=='refined.npz' and (f.parent/'repair.json').is_file()]
    doc=read(parent/'report.json')
    def get(name):
        f,=[Path(k) for k in doc['input_sha256'] if k.endswith('/'+name)]
        assert digest(f)==doc['input_sha256'][str(f)]
        return f
    view,=[f for f in paths if f.name=='view_inputs.npz']
    active=[side for side,c in read(parent/'repair.json')['contact_recovery'].items() if c['task_hand']]
    assert doc['clip']==audit['clip']==read(a.association)['clip']
    assert get('association.json').samefile(a.association)
    assert len(active) in (1,2) and doc['complete']
    x=dict(scene=get('scene.xml').parent,replay=get('replay_receipt.json'),registration=get('audit.json'),
           holosoma=get('dreamcontrol_motion.npz'),human_view=view,object=parent/'object_world.npz',
           video=a.video,association=a.association,parent=parent,hands=active,mode='grasp',probe=a.probe)
    a.output.mkdir(parents=True,exist_ok=False)
    rw.run(doc['clip'],a.output,x)


def frame(m,d,body):
    return d.xpos[body].copy(),d.xmat[body].reshape(3,3).copy()


class Grip:
    digits=('thumb','middle','index')

    def __init__(self,solver,side,start,end):
        self.s=solver
        m,d=self.m,self.d=solver.m,solver.d
        self.side=side
        self.sign=1 if side=='right' else -1
        self.arm=solver.arm_ids(side)
        self.fid=np.array([j for j,n in enumerate(solver.names) if n.startswith(side+'_hand_')])
        assert len(self.fid)==len(self.arm)==7
        self.ac=m.jnt_qposadr[self.arm]
        self.fc=m.jnt_qposadr[self.fid]
        self.wrist=m.body(side+'_wrist_yaw_link').id
        self.shoulder=m.body(side+'_shoulder_pitch_link').id
        self.start=start
        self.end=end
        self.oid=m.body('demo_object').id
        self.mc=m.body_mocapid[self.oid]
        self.obj=solver.obj
        self.hand=solver.hand[side]
        self.groups=[]
        for group in self.digits:
            self.groups.append([j for j in self.hand if '_'+group+'_' in solver.body(j)])
        self.groups.append([j for j in self.hand if not any(j in ids for ids in self.groups)])
        self.tip=np.array([next(g for g in ids if solver.body(g).endswith('_2_link' if i==0 else '_1_link'))
                           for i,ids in enumerate(self.groups[:3])])
        self.palm_ids=np.array(self.hand)
        self.crate=len(solver.active)==2
        solver.pose(solver.parent,start,0)
        self.o,self.B=frame(m,d,self.oid)
        self.rel=(d.xpos[self.shoulder]-self.o)@self.B
        self.path=solver.track[:,:3]
        self.up=np.array([0.,0.,1.])
        if self.crate:
            across=(d.xpos[m.body('left_shoulder_pitch_link').id]-d.xpos[m.body('right_shoulder_pitch_link').id])@self.B
            k=np.argmax(abs(across[:2]))
            self.inward=np.eye(3)[k]*np.sign(across[k])*self.sign
            self.rail=max((int(g) for g in self.obj if m.geom_size[g,1-k]>.06 and
                            m.geom_pos[g]@self.inward<-.05),key=lambda g:m.geom_pos[g,2])
            self.center=m.geom_pos[self.rail].copy()
            self.axis=unit(np.cross(self.inward,self.up))
            self.length=m.geom_size[self.rail,1-k]
        else:
            if all(m.geom_type[j]==mj.mjtGeom.mjGEOM_CYLINDER for j in self.obj):
                j=max(self.obj,key=lambda j:m.geom_size[j,1])
                self.axis=self.B.T@d.geom_xmat[j].reshape(3,3)[:,2]
                self.center=m.geom_pos[j].copy()
            else:
                a,b=[(d.geom_xpos[m.geom('fitted_bottle_frustum_'+str(i)).id]-self.o)@self.B for i in (0,39)]
                self.axis=unit(b-a)
                self.center=(a+b)/2
            radial=self.center-self.rel
            self.inward=unit(radial-self.axis*(radial@self.axis))
        self.arms=set(self.arm.tolist())
        self.sample=np.unique(np.linspace(start,end,9,dtype=int))
        print(side,'shoulder',self.rel.round(3),'center',self.center.round(3),'axis',self.axis.round(3),
              'inward',self.inward.round(3),flush=True)

    def basis(self,angle,flip=1):
        if self.crate:
            x=turn(self.axis,angle)@(-self.up)
            y=turn(self.axis,angle)@self.inward*self.sign
        else:
            x=turn(self.axis,angle)@self.inward
            y=np.cross(self.axis*flip,x)
        return np.column_stack([x,y,np.cross(x,y)])

    def distances(self):
        m,d=self.m,self.d
        ids=self.palm_ids
        bounds=np.linalg.norm(d.geom_xpos[ids,None]-d.geom_xpos[self.obj],axis=2)
        bounds-=m.geom_rbound[ids,None]+m.geom_rbound[self.obj]
        gaps=np.full(len(ids),.35)
        for i,j in enumerate(ids):
            for k in np.argsort(bounds[i]):
                if bounds[i,k]>gaps[i]:
                    break
                gaps[i]=min(gaps[i],mj.mj_geomDistance(m,d,j,self.obj[k],.35,None))
        return gaps

    def shape(self,basis,location):
        """Fit the three digits on opposite sides in an isolated wrist frame."""
        m,d=self.m,self.d
        self.s.pose(self.s.parent,self.start,0)
        W,U=frame(m,d,self.wrist)
        V=U@basis.T
        d.mocap_quat[self.mc]=Rot.from_matrix(V).as_quat()[[3,0,1,2]]
        sign=self.sign
        seed=np.array([0.,-.38,-.86,1.12,.74,1.12,.74]) if self.crate else np.array([0.,.02,-.93,.52,1.24,.52,1.24])
        seed[1:]*=sign
        start=np.r_[([.136,.055] if self.crate else [.121,.061]),seed]
        lo,hi=m.jnt_range[self.fid].T
        lower,upper=np.r_[.092,.025,lo],np.r_[.169,.097,hi]
        indices=[self.hand.index(j) for j in self.tip]
        def residual(v,show=False):
            c=np.array([v[0],v[1]*sign,0])
            d.qpos[self.fc]=v[2:]
            d.mocap_pos[self.mc]=W+U@c-V@location
            mj.mj_fwdPosition(m,d)
            g=self.distances()
            xyz=(d.geom_xpos[self.tip]-W)@U-c
            # Thumb and opposing fingers must straddle the section, including
            # the curved pads. Keep thumb on the medial side of a crate rail.
            if self.crate:
                target=np.array([[.004,.026],[.008,-.026],[.008,-.026]])
            else:
                target=np.array([[-.041,.025],[.044,.022],[.044,.022]])
            xyz[:,1]*=sign
            bias=(xyz[:,:2]-target).ravel()
            return np.r_[np.minimum(0,g-.00021)*6000,(g[indices]-.00044)*1450,
                         bias*24,(v-start)*np.r_[12,12,np.ones(7)*.18]]
        fit=least_squares(residual,start,bounds=(lower,upper),max_nfev=42,diff_step=1e-4)
        residual(fit.x)
        g=self.distances()
        v=fit.x
        return np.array([v[0],v[1]*sign,0.]),v[2:],g

    def pose_error(self,target,U):
        p,R=frame(self.m,self.d,self.wrist)
        return np.r_[target-p,.105*Rot.from_matrix(U@R.T).as_rotvec()]

    def wrist_jac(self,dofs):
        P,A=np.empty((2,3,self.m.nv))
        mj.mj_jacBody(self.m,self.d,P,A,self.wrist)
        return np.vstack([P[:,dofs],.105*A[:,dofs]])

    def seek(self,initial,i,p,U,iters):
        row=initial.copy()
        ids=self.arm
        qa=self.ac
        lo,hi=self.m.jnt_range[ids].T
        for k in range(iters):
            self.s.set_pose(row,i)
            mj.mj_comPos(self.m,self.d)
            e=self.pose_error(p,U)
            if np.linalg.norm(e)<4e-5:break
            A=self.wrist_jac(self.m.jnt_dofadr[ids])
            cost=.0005 if k<6 else .00006
            H=A.T@A+cost*np.eye(len(ids))
            grad=A.T@e+.00001*(initial[qa]-row[qa])
            inc=np.linalg.solve(H,grad)
            bad=((row[qa]<=lo+.0001)&(inc<0))|((row[qa]>=hi-.0001)&(inc>0))
            if bad.any():
                H[bad,bad]+=1.
                inc=np.linalg.solve(H,grad)
            row[qa]=np.clip(row[qa]+inc/max(1.,abs(inc).max()/.35),lo,hi)
        self.s.set_pose(row,i)
        return row,np.linalg.norm(self.pose_error(p,U))

    def find(self):
        choices=[]
        if self.crate:
            near=np.sign(self.rel@self.axis)
            options=[(angle,1,z*near,tilt) for angle in (0.,-.32,.32,-.62,.62)
                     for z in (.065,.087) for tilt in (0.,.4,.78,1.08)]
        else:
            options=[(angle,flip,z,tilt) for flip in (1,-1) for angle in np.arange(-1.5,1.51,.375)
                     for z in (-.024,.026) for tilt in (0.,.36,.75)]
        cache={}
        for angle,flip,z,tilt in options:
            basis=self.basis(angle,flip)
            location=self.center+self.axis*z
            if self.crate:
                basis=turn(self.inward,near*tilt)@basis
            else:
                basis=turn(basis[:,1],flip*tilt)@basis
            key=(angle if self.crate else flip,tilt)
            if key not in cache:
                seed=np.array([.104,.064]) if self.crate else np.array([.118,.057])
                cache[key]=(np.r_[seed[0],seed[1]*self.sign,0.],None,np.zeros(1))
            c,f,g=cache[key]
            U=self.B@basis
            offset=self.B@location-U@c
            errors=[];costs=[]
            for i in self.sample:
                seed=self.s.parent[i]
                row,e=self.seek(seed,i,self.path[i]+offset,U,13)
                errors.append(e)
                costs.append(np.linalg.norm((row-seed)[self.ac]))
            score=np.mean(errors)+.62*max(errors)+.008*np.mean(costs)+max(-g.min(),0)*4
            choices.append((score,angle,flip,z,basis,location,tilt,errors))
        choices.sort(key=lambda c:c[0])
        for score,ang,flip,z,off,U,f,err in choices[:3]:
            print('GRIP',round(score,4),round(ang,2),flip,z,'mm',np.round(np.array(err)*1000,2),flush=True)
        best=np.inf
        for score,ang,flip,z,basis,location,tilt,err in choices[:6]:
            c,f,gaps=self.shape(basis,location)
            penalty=max(0,-gaps.min())*40+10*max(gaps[self.hand.index(j)] for j in self.tip)
            print('FIT',round(score,3),round(ang,3),tilt,z,'gaps mm',np.round(gaps*1000,2),flush=True)
            if score+penalty<best:
                best=score+penalty
                self.U=self.B@basis
                self.offset=self.B@location-self.U@c
                self.f=f
                self.info=dict(angle=float(ang),flip=flip,tilt=tilt,location=z,position=self.offset.tolist(),
                               rotation=self.U.tolist(),fingers=f.tolist(),sample_errors_m=np.asarray(err).tolist())
            if penalty<.006:break


def solve(inputs,dest,meta,save,review,m,d,set_pose,kinds,R,local,names,gap,support,track,camera):
    from locality_ik import LocalityIK
    with np.load(inputs['parent']/'refined.npz') as file:
        assert list(file['joint_names'])==names
        parent=file['qpos']
    solver=LocalityIK(m,d,set_pose,kinds,R,local,parent,names)
    solver.geometry()
    solver.active=inputs['hands']
    solver.support=gap
    solver.support_geoms=support
    solver.world_object=track[:,:3]
    moving=moving_frames(track[:,:3])
    first,last=np.flatnonzero(moving)[[0,-1]]
    start=int(first)-2
    end=int(last)+1 if len(solver.active)==2 else len(parent)-1
    assert 0<start<end<len(parent)
    np.testing.assert_allclose(abs(local[:,3:]@local[0,3:]),1.,atol=1e-5)
    grips=[]
    for side in solver.active:
        g=Grip(solver,side,start,end)
        g.find()
        grips.append(g)
    if inputs['probe']:
        meta.update(complete=True,diagnostic_only=True)
        save()
        return
    raise ValueError('Use --probe to measure reachability')


if __name__=='__main__':
    driver()
