"""Optional candidate surface; keeps SMPL-X's original cached skeleton."""
from pathlib import Path
import numpy as np
import torch
import json
import types

def multiply(a,b):
    aw,av=a[...,:1],a[...,1:];bw,bv=b[...,:1],b[...,1:]
    return torch.cat((aw*bw-(av*bv).sum(-1,keepdim=True),aw*bv+bw*av+torch.cross(av,bv,dim=-1)),dim=-1)

def dual_quaternion_forward(self,body_pose,betas,global_orient,transl=None,rotation_type='aa'):
    from pytorch3d.transforms import axis_angle_to_matrix,matrix_to_quaternion
    from hmr4d.utils.body_model.smplx_lite import batch_rigid_transform_v2
    if rotation_type!='aa':raise ValueError('Candidate DQS supports axis-angle parameters')
    other=self.other_default_pose.expand(*body_pose.shape[:-1],-1)
    full=torch.cat((global_orient,body_pose,other),-1)
    rot=axis_angle_to_matrix(full.reshape(-1,55,3))
    skeleton=self.get_skeleton(betas)
    transforms=batch_rigid_transform_v2(rot,skeleton,self.parents)[1]
    real=matrix_to_quaternion(transforms[...,:3,:3])
    translation=torch.cat((torch.zeros_like(real[...,:1]),transforms[...,:3,3]),-1)
    dual=.5*multiply(translation,real)
    dominant=self.lbs_weights.argmax(1)
    sign=torch.where(torch.einsum('bvk,bjk->bvj',real[:,dominant],real)<0,-1.,1.)
    weight=sign*self.lbs_weights[None]
    qr=torch.einsum('bvj,bjk->bvk',weight,real);qd=torch.einsum('bvj,bjk->bvk',weight,dual)
    length=qr.norm(dim=-1,keepdim=True).clamp_min(1e-8);qr=qr/length;qd=qd/length
    qd=qd-qr*(qr*qd).sum(-1,keepdim=True)
    feature=(rot[:,1:]-torch.eye(3,device=rot.device,dtype=rot.dtype)).reshape(-1,486)
    posed=self.v_template+torch.einsum('bk,vck->bvc',betas,self.shapedirs)
    if self.surface_pose_correctives:
        posed=posed+torch.einsum('bk,kvc->bvc',feature,self.posedirs)
    conjugate=torch.cat((qr[...,:1],-qr[...,1:]),-1)
    point=torch.cat((torch.zeros_like(posed[...,:1]),posed),-1)
    result=multiply(multiply(qr,point),conjugate)[...,1:]+2*multiply(qd,conjugate)[...,1:]
    if transl is not None:result=result+transl[...,None,:]
    return result

def load_surface(model,folder):
    path=Path(folder)/'human_surface_model.npz'
    if not path.exists():return model
    data=np.load(path)
    for name in ['v_template','shapedirs','posedirs','lbs_weights']:
        value=data[name]
        if not np.isfinite(value).all():raise ValueError(f'Nonfinite surface field {name}')
        setattr(model,name,torch.as_tensor(value,dtype=model.v_template.dtype,device=model.v_template.device))
    model.faces=data['faces']
    if not torch.allclose(model.lbs_weights.sum(1),torch.ones(len(model.v_template),device=model.v_template.device),atol=1e-5):
        raise ValueError('Invalid transferred skinning weights')
    settings=Path(folder)/'human_surface_settings.json'
    if settings.exists() and json.loads(settings.read_text()).get('skinning')=='dual_quaternion':
        model.surface_pose_correctives=json.loads(settings.read_text()).get('pose_correctives',True)
        model.forward=types.MethodType(dual_quaternion_forward,model)
    return model
