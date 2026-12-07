"""Exact nearby static boxes for continuous skin/scene collision checks."""
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from fit_demo_dreamcontrol_hands import belongs


def static_box_surface(model, data, metadata, endpoints):
    rotation=np.asarray(metadata['camera_to_robotworld_rotation'])
    scale=metadata['human_to_robot_scale'];origin=np.asarray(metadata['camera_position'])
    world=endpoints.reshape(-1,3)@rotation.T*scale+origin
    # Both the corrected endpoints and the candidate path may differ from the
    # underlying parametric skin by 2 cm. Include the sum of those bounds.
    margin=.04*abs(scale)+.001
    lo=world.min(0)-margin;hi=world.max(0)+margin
    pelvis=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'pelvis')
    obj=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'demo_object')
    corners=np.indices((2,2,2)).reshape(3,-1).T*2-1
    box_faces=ConvexHull(corners).simplices
    vertices=[];faces=[];names=[]
    for g in range(model.ngeom):
        body=int(model.geom_bodyid[g])
        if not model.geom_contype[g] or model.geom_type[g]!=mujoco.mjtGeom.mjGEOM_BOX or belongs(model,body,pelvis) or belongs(model,body,obj):continue
        points=(corners*model.geom_size[g])@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
        if np.any(points.max(0)<lo) or np.any(points.min(0)>hi):continue
        faces.append(box_faces+8*len(vertices));vertices.append((points-origin)@rotation/scale)
        names.append(mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,g))
    return (np.concatenate(vertices) if vertices else np.empty((0,3)),
            np.concatenate(faces) if faces else np.empty((0,3),dtype=int),names)
