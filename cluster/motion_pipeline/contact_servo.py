"""Batched wrist feedback applied before the immutable encoder in a trial."""
import numpy as np
import torch


def bound(x, length):
    return x*torch.minimum(torch.ones_like(x[..., :1]),
               length/torch.linalg.vector_norm(x,dim=-1,keepdim=True).clamp_min(1e-8))


def rotation(xyzw):
    x,y,z,w = xyzw.unbind(-1)
    rows=(1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
          2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
          2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y))
    return torch.stack(rows,-1).reshape(*xyzw.shape[:-1],3,3)


class Servo:
    """Safety-bounded kinematic adjustment with the actual wrist and shoulder.

    Gains and contact-target tables are fixed at trial initialization. No
    gradients, learned weights, task feedback from the object or environment
    writes. The first control invocation uses the original reset observation.
    """
    def __init__(self,source,doc,path,labels,report):
        assert doc["online"]=="bounded_contact_servo_v1" and abs(source.step_dt-.02)<1e-7
        self.s = source
        self.robot = source.scene["robot"]
        device=source.device
        T=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
        L=lambda x:torch.as_tensor(x,dtype=torch.long,device=device)
        self.wr=L([self.robot.body_names.index(s+"_wrist_yaw_link") for s in ("left","right")])
        self.sh=L([self.robot.body_names.index(s+"_shoulder_pitch_link") for s in ("left","right")])
        self.mid=source.motion_ids.clone()
        self.par=T([doc["gains"][x] for x in labels])
        assert (self.par[:,0]>=0.).all() and (self.par[:,5]<=.151).all()
        self.active=(self.par[:,0]>0)[:,None]
        self.offset=torch.zeros((source.num_envs,2,6),device=device)
        self.log=[]
        data=[]
        for c in source.motion_lib.manifest["clips"]:
            spec,=[v for v in doc["clips"] if v["clip"]==c["clip"]]
            with np.load(path.parent/spec["file"],allow_pickle=False) as z:
                data.append({k:z[k] for k in ("inv","ramp","center","wrist_rotation","shoulder",
                       "columns","contact_anchor","active_hand","lower","upper")})
        self.cols=L(data[0]["columns"])
        for k in ("columns","lower","upper"):
            assert all(np.array_equal(item[k],data[0][k]) for item in data)
        self.low,self.high=T(data[0]["lower"]),T(data[0]["upper"])
        self.anchor=T(np.stack([b["contact_anchor"] for b in data]))[self.mid]
        self.use=T(np.stack([b["active_hand"] for b in data]))[self.mid][:,:,None]*self.active[:,:,None]
        n=max(len(b["inv"]) for b in data)
        self.end=n-1
        for k in ("inv","ramp","center","wrist_rotation","shoulder"):
            stack=[np.concatenate((b[k],np.repeat(b[k][-1:],n-len(b[k]),axis=0))) for b in data]
            setattr(self,k,T(np.stack(stack)))
        report["servo"]=dict(algorithm=doc["online"],dt=source.step_dt,position_increment_limit_m=.005,
             rotation_increment_limit_rad=.021,command_joint_offset_limit_rad=.398,
             signal="Live wrist and shoulder poses only. No observation of actual object, contacts or rewards by the servo.",
             trace="After each step. Columns 0:3 hand point, 3:6 target, 6:9 positional increment integral, 9:12 rotation offset, 12:19 total arm offset on first horizon frame. SI units.")
        # Measured wrist positions in this trace can be reconciled against
        # the stored PhysX poses after the trial. The last row may be a reset.

    def apply(self,now,reference,offset,lo,fraction):
        m=self.mid
        k=(now*30).round().long().clamp(0,self.end)
        links=self.robot.root_physx_view.get_link_transforms()
        ori=rotation(links[:,self.wr,3:7])
        origin=self.s.scene.env_origins[:,None,:]
        shoulder=links[:,self.sh,:3]-origin
        center=links[:,self.wr,:3]-origin+(ori@self.anchor[...,None])[...,0]
        point=self.center[m,k]
        err=point-center+self.par[:,None,3:4]*(shoulder-self.shoulder[m,k])
        rot=self.wrist_rotation[m,k]@ori.transpose(-1,-2)
        skew=rot-rot.transpose(-1,-2)
        dr=.5*skew[:,:,[2,0,1],[1,2,0]]
        gate=self.ramp[m,k]
        gate=torch.lerp(gate[:,0],gate[:,1],self.par[:,4])
        u=self.offset
        u=torch.where((now>.0001)[:,None,None],u,0.)
        raw=torch.cat((err*self.par[:,None,0:1],dr*self.par[:,None,1:2]),dim=2)
        delta=raw*gate[:,None,None]-u*self.par[:,None,2:3]
        shift=bound(u[:,:,:3]+bound(delta[:,:,:3],.005),self.par[:,None,5:6])
        angle=bound(u[:,:,3:]+bound(delta[:,:,3:],.021),.42)
        u=torch.cat([shift,angle],dim=2)*self.use
        self.offset=u
        # Preserve smoothness across lookahead frames and at contact release.
        mid=m[:,None]
        cap=(lo+1).clamp_max(self.end)
        K=torch.lerp(self.inv[mid,lo],self.inv[mid,cap],fraction[:,:,None,None,None])
        change=(K@u[:,None,:,:,None])[...,0]
        raw=offset[:,:,self.cols]+change
        base=reference[:,:,self.cols]
        command=(base+raw.clamp(-.398,.398)).clamp(self.low,self.high)-base
        command=torch.where(self.use[:,None].bool(),command,offset[:,:,self.cols])
        offset[:,:,self.cols]=command
        self.log.append(torch.cat((center,point,u,command[:,0]),dim=-1))
        return offset
