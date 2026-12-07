"""Signed separating-axis bound for two unchanged oriented boxes."""
import numpy as np
from types import SimpleNamespace
import mujoco

def box_separation(center_a,rotation_a,size_a,center_b,rotation_b,size_b):
    axes=np.concatenate([rotation_a.T,rotation_b.T,np.cross(rotation_a.T[:,None,:],rotation_b.T[None,:,:]).reshape(-1,3)])
    lengths=np.linalg.norm(axes,axis=1);axes=axes[lengths>1e-10]/lengths[lengths>1e-10,None]
    delta=np.asarray(center_b)-center_a
    projection=axes@delta
    radius_a=np.abs(axes@rotation_a)@size_a;radius_b=np.abs(axes@rotation_b)@size_b
    gaps=np.abs(projection)-radius_a-radius_b;index=int(np.argmax(gaps))
    normal=axes[index]*(1 if projection[index]>=0 else -1)
    return float(gaps[index]),normal

def stable_contacts(model,data):
    """Replace box/box manifold distances with exact SAT inequalities.

    Other collision primitives and all collision filters remain unchanged.
    A positive SAT gap is a conservative separation bound, not Euclidean
    distance. Keep separate witness points for the two rigid-body Jacobians.
    """
    seen=set()
    for contact in data.contact:
        a,b=int(contact.geom1),int(contact.geom2)
        if model.geom_type[a]!=mujoco.mjtGeom.mjGEOM_BOX or model.geom_type[b]!=mujoco.mjtGeom.mjGEOM_BOX:
            yield contact;continue
        if (a,b) in seen:continue
        seen.add((a,b))
        ca,cb=data.geom_xpos[[a,b]];ra=data.geom_xmat[a].reshape(3,3);rb=data.geom_xmat[b].reshape(3,3)
        sa,sb=model.geom_size[[a,b]]
        gap,n=box_separation(ca,ra,sa,cb,rb,sb)
        da=ra.T@n;db=rb.T@n
        sign=lambda v:np.where(np.abs(v)<1e-9,0.,np.sign(v))
        pa=ca+ra@(sa*sign(da));pb=cb-rb@(sb*sign(db))
        if np.max(np.abs(da))>1-1e-9:
            pa=pb-n*gap
        elif np.max(np.abs(db))>1-1e-9:
            pb=pa+n*gap
        else:
            ea=ra[:,int(np.argmin(np.abs(da)))];eb=rb[:,int(np.argmin(np.abs(db)))]
            t=np.linalg.lstsq(np.column_stack([ea,-eb]),pb-pa,rcond=None)[0]
            pa=pa+ea*t[0];pb=pb+eb*t[1]
        yield SimpleNamespace(geom1=a,geom2=b,dist=gap,frame=np.r_[n,np.zeros(6)],pos=(pa+pb)/2,point1=pa,point2=pb,native_distance=float(contact.dist))
