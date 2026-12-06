"""Triangle versus box interior overlap, using the separating-axis theorem."""
import numpy as np


def triangle_box_overlap(triangles, half_size, tolerance=1e-8):
    """Local box coordinates; shrink by tolerance to exclude mere surface touch."""
    tri=np.asarray(triangles,dtype=float)
    size=np.maximum(np.asarray(half_size,dtype=float)-tolerance,0.)
    result=np.zeros(len(tri),dtype=bool)
    selected=np.flatnonzero(((tri.min(1)<=size)&(tri.max(1)>=-size)).all(1))
    if not len(selected):return result
    t=tri[selected];edges=np.roll(t,-1,axis=1)-t
    axes=np.concatenate([np.cross(edges[:,0],edges[:,1])[:,None,:],
                         np.cross(edges[:,:,None,:],np.eye(3)[None,None,:,:]).reshape(-1,9,3)],axis=1)
    projections=np.einsum('nvc,nac->nav',t,axes)
    radii=np.abs(axes)@size
    usable=np.linalg.norm(axes,axis=2)>1e-12
    separated=usable&((projections.min(2)>radii)|(projections.max(2)<-radii))
    result[selected]=~separated.any(1)
    return result
