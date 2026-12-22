"""Register raw Holosoma replay to the frozen detailed room; never fit motion."""
import hashlib,json,sys,xml.etree.ElementTree as ET
from pathlib import Path
import mujoco,numpy as np,trimesh
from scipy.spatial import ConvexHull,QhullError
from scipy.spatial.transform import Rotation

root=Path.home()/'kevin';base=root/'eval_videos';repo=Path(__file__).resolve().parents[1]
method,clip=sys.argv[1:3];study=base/'motion_extraction_20261217'
source=study/f'holosoma_{method}/review/{clip}'
out=base/f'motion_room_comparison_20261221/{method}/{clip}';out.mkdir(parents=True,exist_ok=False)
assembly_path=base/f'demo_reconstruction_v12_joint_camera_20261214/assemblies/{clip}/parametric_assemblies.json'
room_path=base/f'demo_reconstruction_v12_cloth_ridge_fit_20261214/{clip}/room_planes.json'
glb=base/f'demo_reconstruction_v12_inspection_views_20261214/{clip}/cache/{clip}/scene.glb'
assembly=json.loads(assembly_path.read_text());camera=assembly['camera']
audit=json.loads((source/'audit.json').read_text());reg=audit['source_camera_registration']
R=np.asarray(reg.get('R_first',reg.get('R')));C=np.asarray(reg.get('C_first',reg.get('C')))
T=Rotation.from_matrix(np.asarray(camera['camera_to_world_rotation'])@R.T).as_matrix()
b=np.asarray(camera['position'])-T@C
q=np.load(source/'dreamcontrol_motion.npz')['qpos'];assert np.isfinite(q).all()
donor=repo/'Sim2Real/resources/robots/g1_description/g1_29dof_with_hand.xml'
xml=ET.parse(donor).getroot();xml.find('compiler').set('meshdir',str(donor.parent/'meshes'))
for block in xml.findall('worldbody'):
 for g in list(block.findall('geom')):
  if g.get('type')=='plane':block.remove(g)
model=mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'));d=mujoco.MjData(model)
assert model.nq==q.shape[1]
ids=[g for g in range(model.ngeom) if model.geom_bodyid[g]>0 and model.geom_group[g]<=2 and model.geom_rgba[g,3]>0]
arrays={};geoms=[]
for g in ids:
 kind=int(model.geom_type[g]);size=model.geom_size[g]
 if kind==7:
  m=int(model.geom_dataid[g]);va,vn=model.mesh_vertadr[m],model.mesh_vertnum[m];fa,fn=model.mesh_faceadr[m],model.mesh_facenum[m]
  verts=model.mesh_vert[va:va+vn].copy();faces=model.mesh_face[fa:fa+fn].copy()
 else:
  if kind==6:mesh=trimesh.creation.box(extents=size*2)
  elif kind==2:mesh=trimesh.creation.icosphere(subdivisions=2,radius=size[0])
  elif kind==4:mesh=trimesh.creation.icosphere(subdivisions=2);mesh.vertices*=size
  elif kind==5:mesh=trimesh.creation.cylinder(radius=size[0],height=size[1]*2,sections=24)
  elif kind==3:
   mesh=trimesh.creation.capsule(radius=size[0],height=size[1]*2,count=[12,12])
   mesh.vertices[:,2]-=(mesh.bounds[0,2]+mesh.bounds[1,2])/2
  else:raise ValueError(kind)
  verts,faces=mesh.vertices,mesh.faces
 arrays[f'v{g}']=verts;arrays[f'f{g}']=faces
 mat=int(model.geom_matid[g]);rgba=model.mat_rgba[mat] if mat>=0 else model.geom_rgba[g]
 geoms.append(dict(id=g,rgba=rgba.tolist(),body=model.body(int(model.geom_bodyid[g])).name))
positions=[];rotations=[]
for pose in q:
 d.qpos[:]=pose;mujoco.mj_kinematics(model,d)
 positions.append(d.geom_xpos[ids]@T.T+b);rotations.append(T@d.geom_xmat[ids].reshape(-1,3,3))
np.savez(out/'replay.npz',positions=positions,rotations=rotations,fps=30.,**arrays)
# Conservative per-part room hulls; preserve room in its own coordinates.
scene=trimesh.load(glb,force='scene',process=False);asset=xml.find('asset');world=xml.find('worldbody')
lo=np.min(positions,axis=(0,1))-1;hi=np.max(positions,axis=(0,1))+1;coverage=[];proxies=[]
for node in scene.graph.nodes_geometry:
 tf,key=scene.graph[node];v=trimesh.transform_points(scene.geometry[key].vertices,tf)
 row={'node':node}
 if np.any(v.max(0)<lo) or np.any(v.min(0)>hi):row['status']='outside_motion_bounds'
 else:
  try:
   hull=ConvexHull(v);points=(v[hull.vertices]-b)@T;name=f'room_proxy_{len(proxies)}'
   ET.SubElement(asset,'mesh',name=name,vertex=' '.join(format(float(x),'.12g') for x in points.ravel()))
   ET.SubElement(world,'geom',name=name,type='mesh',mesh=name,contype='0',conaffinity='0',density='0')
   row.update(status='convex_proxy',geom=name);proxies.append(row)
  except QhullError:row['status']='degenerate_unsupported'
 coverage.append(row)
am=mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'));ad=mujoco.MjData(am)
tracked=[g for g in range(model.ngeom) if model.geom_bodyid[g]>0 and (model.geom_contype[g] or model.geom_conaffinity[g])]
pids=[am.geom(x['geom']).id for x in proxies];worst={};frames=[]
for i,pose in enumerate(q):
 ad.qpos[:]=pose;mujoco.mj_kinematics(am,ad);depth=0.
 for g in tracked:
  delta=ad.geom_xpos[pids]-ad.geom_xpos[g];radii=am.geom_rbound[pids]+am.geom_rbound[g]
  for j in np.flatnonzero(np.sum(delta*delta,axis=1)<=radii*radii):
   gap=float(mujoco.mj_geomDistance(am,ad,g,pids[j],.02,None));assert np.isfinite(gap)
   if gap<0:
    depth=max(depth,-gap);key=f'{model.body(int(model.geom_bodyid[g])).name} / {proxies[j]["node"]}'
    if -gap>worst.get(key,{}).get('depth_m',0):worst[key]={'depth_m':-gap,'frame':i}
 frames.append(depth)
inputs=[source/'dreamcontrol_motion.npz',source/'audit.json',assembly_path,room_path,glb,donor,Path(__file__)]
report=dict(method=method,clip=clip,frames=len(q),fps=30,geometry=geoms,camera=camera,
 registration={'rotation':T.tolist(),'translation':b.tolist(),'type':'constant first-camera rigid coordinate registration; no scale or joint fitting'},
 input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
 source_motion_modified=False,joint_values_and_timing_unchanged=True,task_object='fixed room reference pose; no grasp attachment or object trajectory inferred',
 parent_audit=audit,room_collision=dict(maximum_proxy_penetration_m=max(frames),frames_over_1mm=sum(v>.001 for v in frames),worst_pairs=worst,coverage=coverage),
 limitations=['Room per-part convex proxies can overestimate collisions on concave objects.','Checks at recorded frames only, not swept or dynamic validation.','Registration retains camera/gravity/scale errors; no floor correction.','Source intrinsics differ by extractor; room camera stays fixed.'],accepted=False)
(out/'audit.json').write_text(json.dumps(report,indent=2));print('EXPORT_COMPLETE',method,clip,flush=True)
