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


def held_object_surface(model,data,metadata):
    """Conservative closed object solids for an isolated, fixed-object solve."""
    rotation=np.asarray(metadata['camera_to_robotworld_rotation']);scale=metadata['human_to_robot_scale'];origin=np.asarray(metadata['camera_position'])
    obj=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'demo_object')
    vertices=[];faces=[];names=[];count=0
    for g in range(model.ngeom):
        if not model.geom_contype[g] or not belongs(model,int(model.geom_bodyid[g]),obj):continue
        if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX:
            points=(np.indices((2,2,2)).reshape(3,-1).T*2-1)*model.geom_size[g]
        elif model.geom_type[g]==mujoco.mjtGeom.mjGEOM_CYLINDER:
            # A circumscribed 128-gon contains the analytic cylinder, so a
            # mesh-clear candidate cannot hide an analytic surface penetration.
            theta=np.arange(128)*2*np.pi/128
            radius,height=conservative_cylinder_dimensions(model.geom_size[g])
            points=np.array([[radius*np.cos(t),radius*np.sin(t),z] for z in [-height,height] for t in theta])
        else:raise ValueError('Unsupported object collider in isolated contact surface solve')
        faces.append(ConvexHull(points).simplices+count);count+=len(points)
        world=points@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
        vertices.append((world-origin)@rotation/scale);names.append(mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,g))
    return np.concatenate(vertices),np.concatenate(faces),names


def conservative_cylinder_dimensions(size):
    """Outer radius/half-height of the existing 128-gon CCD envelope."""
    return (float(size[0])+1e-6)/np.cos(np.pi/128), float(size[1])+1e-6
