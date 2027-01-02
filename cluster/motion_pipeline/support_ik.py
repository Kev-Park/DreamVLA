"""Reference-leg IK with fixed demonstrated ankle transforms.

Plan translations in world metres without moving the physical root. Solve
both six-revolute-joint legs for their original ankle frames at every time.
The leg deltas are ordinary G1 motion commands. The screen measures actual
ankle travel in the resulting unconstrained rollouts separately.
"""
import hashlib
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation


def mv(R,x):
    return (R@x[...,None])[...,0]


def norm(x):
    return np.linalg.norm(x,axis=-1)


def leg_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x,dtype="<f8").tobytes()).hexdigest()


class SupportIK:
    def __init__(self,model,q,obj,names):
        self.model=model
        self.names=names
        self.cols=np.array([i for i,n in enumerate(names[:29])
                           if any(s in n for s in ("hip_","knee_","ankle_"))])
        m,d=model.m,model.d
        self.q=q
        jids=[m.joint(names[k]).id for k in self.cols]
        self.order=np.argsort(jids)
        assert len(self.cols)==12
        legs=np.array(jids)[self.order]
        self.ankles=[model.ankles[s] for s in ("left","right")]
        for k,foot in enumerate(self.ankles):
            chain=legs[6*k:6*k+6]
            assert all(model.belongs(foot,int(m.jnt_bodyid[i])) for i in chain)
            assert all(m.jnt_type[i]==mj.mjtJoint.mjJNT_HINGE for i in chain)
        self.jcols=m.jnt_qposadr[jids]
        self.ang=q[:,self.cols+7]
        low,high=m.jnt_range[jids].T
        self.low=np.maximum(-.394,low-self.ang)
        self.high=np.minimum(.394,high-self.ang)
        assert self.low.max()<.0001 and self.high.min()>-.0001
        self.frames=[]
        for i in range(len(q)):
            model.pose(q[i],obj[i],names,collisions=False)
            self.frames.append((d.qpos[:7].copy(),d.xpos[self.ankles],
                      d.xmat[self.ankles],d.xaxis[legs],d.xanchor[legs]))
        self.root,self.feet,self.matrix,axes,pivots=map(np.stack,zip(*self.frames))
        self.axes=axes.reshape(-1,6,3)
        self.pivots=pivots.reshape(-1,6,3)
        self.P=self.feet.reshape(-1,3)
        self.eye=np.broadcast_to(np.eye(3),(len(self.P),3,3))
        self.ground={}

    def fk(self,delta):
        """Product of exponentials at the observed calibration, in registered coordinates."""
        R,b=self.eye,np.zeros_like(self.P)
        axis,origin=[],[]
        for j in range(6):
            a,p=self.axes[:,j],self.pivots[:,j]
            axis.append(mv(R,a))
            origin.append(b+mv(R,p))
            inc=Rotation.from_rotvec(a*delta[:,j,None]).as_matrix()
            b=b+mv(R,p-mv(inc,p))
            R=R@inc
        pos=mv(R,self.P)+b
        axis=np.stack(axis,1)
        linear=np.cross(axis,pos[:,None,:]-np.stack(origin,1))
        rot=Rotation.from_matrix(R).as_rotvec()
        return pos,rot,np.concatenate((linear,.17*axis),axis=2).transpose(0,2,1)

    def solve(self,world,*,reset_frames=31):
        world=world.copy().astype(float)
        assert reset_frames in (4,31)
        assert world.shape==(len(self.q),3) and not world[:reset_frames].any()
        assert np.isfinite(world).all() and norm(world).max()<.16
        key=(leg_hash(world),reset_frames)
        if key in self.ground:
            return self.ground[key]
        du=np.repeat(world@self.model.R,2,axis=0)
        gain=1.
        for _ in range(10):
            delta=np.zeros((len(self.P),6))
            for j in range(11):
                pos,rot,J=self.fk(delta)
                err=np.c_[pos-self.P+gain*du,.17*rot]
                if np.max(np.abs(err))<1.e-6:
                    break
                A=J.transpose(0,2,1)
                step=np.linalg.solve(A@J+np.eye(6)*.00005,A@err[...,None])[...,0]
                delta-=step/np.maximum(1.,np.max(np.abs(step),axis=1,keepdims=True)/.24)
            pos,rot,_=self.fk(delta)
            y=delta.reshape((-1,12))[:,np.argsort(self.order)]
            y[:reset_frames]=0.
            if ((y>=self.low-.00001).all() and (y<=self.high+.00001).all() and
                    norm(pos-self.P+gain*du).max()<.00055 and norm(rot).max()<.003):
                break
            gain*=.74
        else:
            # An infeasible trial must not silently masquerade as a squat.
            raise RuntimeError(("Support IK failed",key,gain))
        receipt=self.verify(y,world*gain)
        receipt.update(scale=float(gain),requested_mm=float(norm(world).max()*1000),
                       reset_frames=reset_frames,
                       displacement_sha256=leg_hash(world*gain),
                       displacement_10hz_mm=(1000*world[::3]*gain).round(5).tolist())
        self.ground[key]=(y,receipt)
        return y,receipt

    def verify(self,y,world):
        """Independently replay with native MuJoCo kinematics, including both sole orientations."""
        m,d=self.model.m,self.model.d
        positions=[]
        matrices=[]
        for k,dx in enumerate(world@self.model.R):
            d.qpos[:7]=self.root[k]
            d.qpos[:3]+=dx
            d.qpos[self.jcols]=self.ang[k]+y[k]
            mj.mj_kinematics(m,d)
            positions.append(d.xpos[self.ankles])
            matrices.append(d.xmat[self.ankles])
        p=norm(np.stack(positions)-self.feet)
        rel=np.stack(matrices).reshape(-1,3,3)@self.matrix.reshape(-1,3,3).transpose(0,2,1)
        e=Rotation.from_matrix(rel).magnitude()
        assert p.max()<.001 and e.max()<.004
        return dict(max_position_mm=float(1000*p.max()),max_rotation_rad=float(e.max()),
                    max_leg_change_rad=float(np.abs(y).max()),leg_sha256=leg_hash(y),
                    peak_virtual_translation_mm=float(1000*norm(world).max()))
