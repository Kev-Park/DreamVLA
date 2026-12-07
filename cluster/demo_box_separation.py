"""Signed separating-axis bound for two unchanged oriented boxes."""
import numpy as np

def box_separation(center_a,rotation_a,size_a,center_b,rotation_b,size_b):
    axes=np.concatenate([rotation_a.T,rotation_b.T,np.cross(rotation_a.T[:,None,:],rotation_b.T[None,:,:]).reshape(-1,3)])
    lengths=np.linalg.norm(axes,axis=1);axes=axes[lengths>1e-10]/lengths[lengths>1e-10,None]
    delta=np.asarray(center_b)-center_a
    projection=axes@delta
    radius_a=np.abs(axes@rotation_a)@size_a;radius_b=np.abs(axes@rotation_b)@size_b
    gaps=np.abs(projection)-radius_a-radius_b;index=int(np.argmax(gaps))
    normal=axes[index]*(1 if projection[index]>=0 else -1)
    return float(gaps[index]),normal
