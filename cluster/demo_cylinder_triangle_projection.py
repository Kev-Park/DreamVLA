"""Small conservative translations separating skin triangles from a cylinder."""
import numpy as np
from demo_triangle_cylinder import triangle_cylinder_overlap


def cylinder_triangle_step(vertices, faces, radius, half_height, clearance=2e-5):
    triangles=vertices[faces]
    hits=triangle_cylinder_overlap(triangles,radius,half_height)
    moves=np.zeros_like(vertices)
    for face in faces[hits]:
        tri=vertices[face]
        normal=np.cross(tri[1]-tri[0],tri[2]-tri[0])
        radial=np.c_[np.vstack([tri[:,:2],tri[:,:2].mean(0)]),np.zeros(4)]
        axes=np.vstack([normal,radial,[0.,0.,1.]])
        lengths=np.linalg.norm(axes,axis=1);axes=axes[lengths>1e-12]/lengths[lengths>1e-12,None]
        axes=np.vstack([axes,-axes])
        # Cylinder support is analytic. Translate the whole triangle beyond
        # one supporting plane; this is sufficient for strict separation.
        support=radius*np.linalg.norm(axes[:,:2],axis=1)+half_height*np.abs(axes[:,2])
        distance=support+clearance-(tri@axes.T).min(0)
        choice=int(np.argmin(distance));step=distance[choice]*axes[choice]
        if distance[choice]<0:raise RuntimeError('Overlap and separating-plane checks disagree')
        if distance[choice]>.005:raise RuntimeError('Triangle correction exceeds bounded 5 mm step; refit pose')
        for vertex in face:
            if np.linalg.norm(step)>np.linalg.norm(moves[vertex]):moves[vertex]=step
    return moves,int(hits.sum())
