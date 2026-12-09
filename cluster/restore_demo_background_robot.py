"""Register an editable articulated background G1 to source-image landmarks.

OBJ links are regenerable render caches. Joint positions, model XML, placement,
scale, source annotations and hashes remain explicit authoritative parameters.
"""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import trimesh

p=argparse.ArgumentParser();p.add_argument('assemblies',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
a.destination.mkdir(parents=True,exist_ok=False)
source=Path.home()/'kevin/eval_videos/demo_reconstruction_v12/clip01/g1_articulated.xml'
model=mujoco.MjModel.from_xml_path(str(source));state=mujoco.MjData(model)
state.qpos[7:]=0.;mujoco.mj_forward(model,state)
links=[]
for i in range(model.ngeom):
    if model.geom_group[i]!=1 or model.geom_type[i]!=mujoco.mjtGeom.mjGEOM_MESH:continue
    mi=model.geom_dataid[i];v=model.mesh_vertadr[mi];f=model.mesh_faceadr[mi]
    vertices=model.mesh_vert[v:v+model.mesh_vertnum[mi]]@state.geom_xmat[i].reshape(3,3).T+state.geom_xpos[i]
    links.append((i,vertices,model.mesh_face[f:f+model.mesh_facenum[mi]].copy()))
if not links:raise ValueError('No articulated visual links')
bottom=min(v[:,2].min() for _,v,_ in links);top=max(v[:,2].max() for _,v,_ in links)
shared=None
for clip in range(1,7):
    name=f'clip{clip:02d}';target=a.destination/name;target.mkdir()
    spec=json.loads((a.assemblies/name/'parametric_assemblies.json').read_text());scale=spec['table']['width']/1.525
    parts=spec['mobile_stand']['parts'];base=next(x for x in parts if x['name']=='base_beam_0');mast=next(x for x in parts if x['name']=='mast')
    origin=np.array(mast['start']);axis=np.array(base['end'])-base['start'];axis/=np.linalg.norm(axis);basis=np.stack([axis,np.cross([0,0,1],axis),[0,0,1]],axis=1)
    camera=spec['camera'];C=np.array(camera['position']);R=np.array(camera['camera_to_world_rotation']);K=np.array(camera['intrinsics'])
    if shared is None:
        # Agent-annotated neutral robot center, not human tracker output.
        foot_pixel=np.array([272.,709.]);head_pixel=np.array([269.,288.])
        ray=R@np.linalg.solve(K,[*foot_pixel,1.]);ground=C+ray*(-C[2]/ray[2])
        def project(x):
            q=(x-C)@R@K.T;return q[:2]/q[2]
        def residual(x):return project(ground+[0,0,(top-bottom)*x[0]])-head_pixel
        fit=least_squares(residual,[scale],bounds=([.3],[1.5]))
        yaw=np.arctan2(C[1]-ground[1],C[0]-ground[0])
        shared=dict(local_ground=((ground-origin)@basis/scale).tolist(),scale_ratio=float(fit.x[0]/scale),
            yaw_relative=float(yaw-np.arctan2(axis[1],axis[0])),head_residual_px=residual(fit.x).tolist())
    ground=origin+basis@np.array(shared['local_ground'])*scale
    robot_scale=shared['scale_ratio']*scale;yaw=shared['yaw_relative']+np.arctan2(axis[1],axis[0]);rz=Rotation.from_euler('z',yaw).as_matrix()
    cache=[]
    for i,v,f in links:
        points=v.copy();points[:,2]-=bottom;points=points*robot_scale@rz.T+ground
        file=target/f'background_link_{i}.obj';trimesh.Trimesh(points,f,process=False).export(file)
        cache.append(dict(file=str(file),rgba=model.geom_rgba[i].tolist(),source_geom=int(i),sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    spec['background_robot']=dict(model_xml=str(source),model_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        joint_positions=state.qpos[7:].tolist(),ground_position=ground.tolist(),scale=robot_scale,yaw=yaw,
        shared_registration=shared,render_cache=cache,
        provenance='Actual G1 visual links articulated by MuJoCo; neutral joints and source clip01 head/foot center annotations',
        limitations=['Neutral joint pose is a prior; full silhouette alignment pending','No contact or collision certificate','Shared stand-relative registration requires per-clip visual checks'])
    (target/'parametric_assemblies.json').write_text(json.dumps(spec,indent=2));print('BACKGROUND_ROBOT_READY',name,flush=True)
