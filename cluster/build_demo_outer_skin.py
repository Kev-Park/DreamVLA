"""Reconstruct a canonical outer skin and transfer the original parametric rig.

Only the unposed body is remeshed. Posed limb intersections are never unioned
away. The output retains pose/shape blend shapes and the original skeleton.
"""
import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from repair_demo_rest_surface import intersections

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--surface',type=Path);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();dst.mkdir(parents=True,exist_ok=False)
torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
m=SmplxLite().eval();betas=np.load(src/'human_parameters.npz')['incam_betas'][0]
original=m.v_template.numpy()+np.einsum('vck,k->vc',m.shapedirs.numpy(),betas)
mesh=trimesh.Trimesh(vertices=original,faces=m.faces,process=False)
print('CANONICAL_SOURCE',len(mesh.vertices),len(mesh.faces),flush=True)
if a.surface is None:
    vox=mesh.voxelized(.004).fill()
    surface=vox.marching_cubes
    surface.apply_transform(vox.transform)
    # Small fairing removes voxel stairsteps without welding posed body parts.
    trimesh.smoothing.filter_taubin(surface,lamb=.5,nu=.53,iterations=5)
else:
    import fast_simplification
    prior=np.load(a.surface)
    pv=prior['v_template']+np.einsum('vck,k->vc',prior['shapedirs'],prior['reference_betas'])
    sv,sf=fast_simplification.simplify(pv,prior['faces'],.88)
    surface=trimesh.Trimesh(sv,sf,process=False)
v=np.asarray(surface.vertices);faces=np.asarray(surface.faces)
tri=original[m.faces];tree=cKDTree(tri.mean(1));ids=[];weights=[];distances=[]
for start in range(0,len(v),512):
    points=v[start:start+512];_,candidate=tree.query(points,k=24)
    closest=trimesh.triangles.closest_point(tri[candidate].reshape(-1,3,3),np.repeat(points,24,axis=0)).reshape(-1,24,3)
    d=((closest-points[:,None])**2).sum(2);best=d.argmin(1);chosen=candidate[np.arange(len(points)),best]
    closest=closest[np.arange(len(points)),best]
    bary=trimesh.triangles.points_to_barycentric(tri[chosen],closest)
    ids.append(m.faces[chosen]);weights.append(bary);distances.extend(np.sqrt(d[np.arange(len(points)),best]))
ids=np.concatenate(ids);weights=np.concatenate(weights)
def transfer(array):return np.einsum('vi,vi...->v...',weights,array[ids])
shapedirs=transfer(m.shapedirs.numpy());posedirs=transfer(m.posedirs.numpy().transpose(1,2,0)).transpose(2,0,1)
lbs=transfer(m.lbs_weights.numpy());lbs=np.maximum(lbs,0);lbs/=lbs.sum(1,keepdims=True)
offset_template=v-np.einsum('vck,k->vc',shapedirs,betas)
crossings=intersections(v,faces)
np.savez(dst/'human_surface_model.npz',v_template=offset_template.astype(np.float32),faces=faces,shapedirs=shapedirs.astype(np.float32),posedirs=posedirs.astype(np.float32),lbs_weights=lbs.astype(np.float32),source_vertex_ids=ids,source_barycentric=weights,reference_betas=betas)
receipt=dict(candidate_only=True,canonical_only=True,posed_motion_checked=False,vertices=len(v),faces=len(faces),canonical_intersections=len(crossings),surface_distance_max_m=float(max(distances)),surface_distance_mean_m=float(np.mean(distances)),pitch_m=.004,skeleton_preserved=True,pose_and_shape_blends_preserved=True,source=str(src))
(dst/'outer_skin_audit.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
