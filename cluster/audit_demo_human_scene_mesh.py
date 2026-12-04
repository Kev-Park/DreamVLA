"""Test SMPL-X skin vertices against analytic scene collision solids.

This supplements capsule checks. It does not certify self-intersection or
triangle crossings without an interior vertex, and reports unsupported meshes.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import mujoco
import numpy as np
import torch

from fit_demo_dreamcontrol_hands import belongs, write


def run(folder):
    torch.set_num_threads(1)
    root = Path.home()/'kevin/GVHMR'
    os.chdir(root)
    sys.path.insert(0, str(root))
    from hmr4d.utils.body_model.smplx_lite import SmplxLite
    human = SmplxLite().eval()
    h = np.load(folder/'human_parameters.npz')
    meta = json.loads((folder/'retarget_receipt.json').read_text())
    objects = np.load(folder/'object_motion.npz')
    m = mujoco.MjModel.from_xml_path(str(folder/'scene.xml'))
    d = mujoco.MjData(m)
    pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'pelvis')
    supported = {int(x) for x in [mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_BOX,
                                 mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE,
                                 mujoco.mjtGeom.mjGEOM_CYLINDER]}
    geoms = [g for g in range(m.ngeom) if m.geom_contype[g] and not belongs(m,int(m.geom_bodyid[g]),pelvis)]
    skipped = [mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) for g in geoms if m.geom_type[g] not in supported]
    geoms = [g for g in geoms if m.geom_type[g] in supported]
    worst, counts = {}, {}
    rotation = np.array(meta['camera_to_robotworld_rotation'])
    scale = meta['human_to_robot_scale']
    for start in range(0, len(h['incam_body_pose']), 4):
        params = {k:torch.tensor(h['incam_'+k][start:start+4]) for k in ['body_pose','betas','global_orient','transl']}
        if 'incam_other_pose' in h.files:human.other_default_pose=torch.tensor(h['incam_other_pose'][start:start+4])
        with torch.no_grad():
            vertices = human(**params).numpy() @ rotation.T * scale + meta['camera_position']
        for k, world in enumerate(vertices):
            f = start+k
            d.mocap_pos[0]=objects['position'][f];d.mocap_quat[0]=objects['quaternion_wxyz'][f]
            mujoco.mj_kinematics(m,d)
            for g in geoms:
                v=(world-d.geom_xpos[g])@d.geom_xmat[g].reshape(3,3)
                size=m.geom_size[g];kind=m.geom_type[g]
                if kind==mujoco.mjtGeom.mjGEOM_PLANE:distance=v[:,2]
                elif kind==mujoco.mjtGeom.mjGEOM_BOX:
                    z=np.abs(v)-size
                    distance=np.linalg.norm(np.maximum(z,0),axis=1)+np.minimum(np.max(z,axis=1),0)
                elif kind==mujoco.mjtGeom.mjGEOM_SPHERE:distance=np.linalg.norm(v,axis=1)-size[0]
                elif kind==mujoco.mjtGeom.mjGEOM_CAPSULE:
                    v[:,2]-=np.clip(v[:,2],-size[1],size[1]);distance=np.linalg.norm(v,axis=1)-size[0]
                else:
                    z=np.c_[np.linalg.norm(v[:,:2],axis=1)-size[0],np.abs(v[:,2])-size[1]]
                    distance=np.linalg.norm(np.maximum(z,0),axis=1)+np.minimum(np.max(z,axis=1),0)
                depth=float(max(0,-distance.min()))
                if depth>.0001:
                    name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g)
                    counts[name]=counts.get(name,0)+1
                    if depth>worst.get(name,{}).get('depth_m',0):
                        worst[name]=dict(frame=f,depth_m=depth,interior_vertices=int((distance<-.0001).sum()))
        if start%40==0:print('HUMAN_MESH_FRAME',start,flush=True)
    report=dict(worst=worst,frames_with_intersections_by_geom=counts,unsupported_collision_geoms=skipped,
                scope='SMPL-X skin vertices versus analytic environment/object collision solids; self-intersection and triangle-only crossings are not tested',human_parameters_modified=False)
    write(folder/'human_scene_mesh_audit.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args();run(a.folder.resolve())
