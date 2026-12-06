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
from scipy.spatial import ConvexHull

from fit_demo_dreamcontrol_hands import belongs, write
from demo_triangle_box import triangle_box_overlap


def run(folder, surface_correction=None, surface_sequence=None):
    torch.set_num_threads(1)
    root = Path.home()/'kevin/GVHMR'
    os.chdir(root)
    sys.path.insert(0, str(root))
    from hmr4d.utils.body_model.smplx_lite import SmplxLite
    human = SmplxLite().eval()
    from demo_human_surface import load_surface
    human = load_surface(human,folder)
    h = np.load(folder/'human_parameters.npz')
    correction=np.load(surface_correction) if surface_correction else None
    sequence=np.load(surface_sequence) if surface_sequence else None
    if sequence is not None:
        if not np.array_equal(sequence['faces'],human.faces) or not np.array_equal(sequence['frames'],np.arange(len(sequence['frames']))):raise ValueError('Sequence must match surface topology and start at source frame zero')
        if len(sequence['frames'])>len(h['incam_body_pose']) or not np.isfinite(sequence['offsets']).all():raise ValueError('Invalid surface correction sequence')
    selected_frame=int(correction['source_frame']) if correction is not None and 'source_frame' in correction else 0
    output=surface_correction.parent if surface_correction else surface_sequence.parent if surface_sequence else folder
    meta = json.loads((folder/'retarget_receipt.json').read_text())
    objects = np.load(folder/'object_motion.npz')
    m = mujoco.MjModel.from_xml_path(str(folder/'scene.xml'))
    d = mujoco.MjData(m)
    pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'pelvis')
    supported = {int(x) for x in [mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_BOX,
                                 mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_CAPSULE,
                                 mujoco.mjtGeom.mjGEOM_CYLINDER]}
    geoms = [g for g in range(m.ngeom) if m.geom_contype[g] and not belongs(m,int(m.geom_bodyid[g]),pelvis)]
    skipped = [mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) for g in geoms if m.geom_type[g] not in supported]
    mesh_hulls={}
    for g in geoms:
        if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
            mesh=m.geom_dataid[g];start=m.mesh_vertadr[mesh];count=m.mesh_vertnum[mesh];vertices=m.mesh_vert[start:start+count]
            hull=ConvexHull(vertices);mesh_hulls[g]=(vertices.min(0),vertices.max(0),hull.equations)
    geoms = [g for g in geoms if m.geom_type[g] in supported or g in mesh_hulls]
    skipped=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) for g in range(m.ngeom) if m.geom_contype[g] and not belongs(m,int(m.geom_bodyid[g]),pelvis) and m.geom_type[g] not in supported and g not in mesh_hulls]
    worst, counts = {}, {}
    triangle_box_hits={}
    labels=human.lbs_weights.argmax(1).numpy()
    feet=[np.isin(labels,[7,10]),np.isin(labels,[8,11])]
    digits={name:np.isin(labels,ids) for name,ids in [('left_index',[25,26,27]),('left_middle',[28,29,30]),('left_thumb',[37,38,39]),('right_index',[40,41,42]),('right_middle',[43,44,45]),('right_thumb',[52,53,54])]}
    support_contacts=[]
    rotation = np.array(meta['camera_to_robotworld_rotation'])
    scale = meta['human_to_robot_scale']
    count=len(sequence['frames']) if sequence is not None else len(h['incam_body_pose'])
    for start in ([selected_frame] if correction is not None else range(0,count,4)):
        end=start+1 if correction is not None else min(start+4,count)
        params = {k:torch.tensor(h['incam_'+k][start:end]) for k in ['body_pose','betas','global_orient','transl']}
        if 'incam_other_pose' in h.files:human.other_default_pose=torch.tensor(h['incam_other_pose'][start:end])
        with torch.no_grad():
            vertices = human(**params).numpy()
        if correction is not None:
            if not np.array_equal(correction['faces'],human.faces) or not np.allclose(vertices[0],correction['reference_vertices'],atol=1e-6,rtol=0):raise ValueError('Correction does not match the exact source pose')
            vertices=vertices+correction['offset'][None]
        if sequence is not None:vertices=vertices+sequence['offsets'][start:end]
        vertices=vertices@rotation.T*scale+meta['camera_position']
        for k, world in enumerate(vertices):
            f = start+k
            d.mocap_pos[0]=objects['position'][f];d.mocap_quat[0]=objects['quaternion_wxyz'][f]
            mujoco.mj_kinematics(m,d)
            contact_record=dict(frame=f,sole_gaps_m=[float('inf')]*2,digit_object_gaps_m={name:float('inf') for name in digits})
            for g in geoms:
                v=(world-d.geom_xpos[g])@d.geom_xmat[g].reshape(3,3)
                size=m.geom_size[g];kind=m.geom_type[g]
                if g in mesh_hulls:
                    lo,hi,equations=mesh_hulls[g];inside=np.all((v>=lo)&(v<=hi),axis=1)
                    distance=np.ones(len(v))
                    if inside.any():distance[inside]=(v[inside]@equations[:,:3].T+equations[:,3]).max(1)
                elif kind==mujoco.mjtGeom.mjGEOM_PLANE:distance=v[:,2]
                elif kind==mujoco.mjtGeom.mjGEOM_BOX:
                    z=np.abs(v)-size
                    distance=np.linalg.norm(np.maximum(z,0),axis=1)+np.minimum(np.max(z,axis=1),0)
                    hit=triangle_box_overlap(v[np.asarray(human.faces)],size)
                    if hit.any():
                        name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or str(g)
                        triangle_box_hits.setdefault(name,[]).append(dict(frame=f,triangles=int(hit.sum()),example_faces=np.flatnonzero(hit)[:8].tolist()))
                elif kind==mujoco.mjtGeom.mjGEOM_SPHERE:distance=np.linalg.norm(v,axis=1)-size[0]
                elif kind==mujoco.mjtGeom.mjGEOM_ELLIPSOID:distance=(np.linalg.norm(v/size,axis=1)-1)*min(size)
                elif kind==mujoco.mjtGeom.mjGEOM_CAPSULE:
                    v[:,2]-=np.clip(v[:,2],-size[1],size[1]);distance=np.linalg.norm(v,axis=1)-size[0]
                else:
                    z=np.c_[np.linalg.norm(v[:,:2],axis=1)-size[0],np.abs(v[:,2])-size[1]]
                    distance=np.linalg.norm(np.maximum(z,0),axis=1)+np.minimum(np.max(z,axis=1),0)
                depth=float(max(0,-distance.min()))
                name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or ''
                if name in ['collision_floor','v6_floor_slab']:
                    for index,mask in enumerate(feet):contact_record['sole_gaps_m'][index]=min(contact_record['sole_gaps_m'][index],float(distance[mask].min()))
                if m.body_mocapid[m.geom_bodyid[g]]>=0:
                    for digit,mask in digits.items():contact_record['digit_object_gaps_m'][digit]=min(contact_record['digit_object_gaps_m'][digit],float(np.abs(distance[mask]).min()))
                if depth>1e-8:
                    name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g)
                    counts[name]=counts.get(name,0)+1
                    if depth>worst.get(name,{}).get('depth_m',0):
                        worst[name]=dict(frame=f,depth_m=depth,interior_vertices=int((distance<-1e-8).sum()))
            support_contacts.append(contact_record)
        if start%40==0:print('HUMAN_MESH_FRAME',start,flush=True)
    report=dict(worst=worst,frames_with_intersections_by_geom=counts,unsupported_collision_geoms=skipped,
                scope='SMPL-X skin vertices versus analytic solids and convex mesh collision hulls; self-intersection and triangle-only crossings are not tested',audit_modified_parameters=False)
    report.update(frames_checked=len(support_contacts),full_source_sequence_checked=len(support_contacts)==len(h['incam_body_pose']),surface_correction=str(surface_correction or surface_sequence) if surface_correction or surface_sequence else None,penetration_tolerance_m=1e-8)
    report['triangle_box_interior_overlaps']=triangle_box_hits
    report['scope']='Skin vertices versus analytic solids/convex mesh hulls, plus triangle-interior overlap against boxes. Curved solids and mesh hulls retain vertex-only tests. No continuous-time certificate.'
    write(output/'human_scene_mesh_audit.json',report)
    write(output/'human_support_contact_audit.json',dict(frames=support_contacts,scope='Sampled skin-vertex sole separation and digit-to-object distances. Distances alone do not certify a physically stable grasp.'))
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);g=p.add_mutually_exclusive_group();g.add_argument('--surface-correction',type=Path);g.add_argument('--surface-sequence',type=Path);a=p.parse_args();run(a.folder.resolve(),a.surface_correction.resolve() if a.surface_correction else None,a.surface_sequence.resolve() if a.surface_sequence else None)
