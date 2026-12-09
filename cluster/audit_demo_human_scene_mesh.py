"""Test SMPL-X skin vertices against analytic scene collision solids.

This supplements capsule checks. It does not certify self-intersection or
triangle crossings without an interior vertex, and reports unsupported meshes.
"""
import argparse
import json
import hashlib
import os
from pathlib import Path
import sys

import mujoco
import numpy as np
import torch
from scipy.spatial import ConvexHull

from fit_demo_dreamcontrol_hands import belongs, write
from demo_triangle_box import triangle_box_overlap
from demo_triangle_cylinder import triangle_cylinder_overlap


def run(folder, surface_correction=None, surface_sequence=None, surface_playback=None, output_folder=None):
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
    playback=None
    if surface_playback is not None:
        if sequence is None or correction is not None:raise ValueError('Playback audit requires its endpoint sequence')
        playback=json.loads((surface_playback/'playback_progress.json').read_text())
        if Path(playback['source']).resolve()!=folder.resolve() or Path(playback['sequence']).resolve()!=surface_sequence.resolve():raise ValueError('Playback provenance mismatch')
        output=surface_playback
    if output_folder is not None:
        output=output_folder.resolve();output.mkdir(parents=True,exist_ok=True)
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
    triangle_cylinder_hits={}
    labels=human.lbs_weights.argmax(1).numpy()
    feet=[np.isin(labels,[7,10]),np.isin(labels,[8,11])]
    digits={name:np.isin(labels,ids) for name,ids in [('left_index',[25,26,27]),('left_middle',[28,29,30]),('left_thumb',[37,38,39]),('right_index',[40,41,42]),('right_middle',[43,44,45]),('right_thumb',[52,53,54])]}
    support_contacts=[]
    next_progress_sample=40
    rotation = np.array(meta['camera_to_robotworld_rotation'])
    scale = meta['human_to_robot_scale']
    count=len(sequence['frames']) if sequence is not None else len(h['incam_body_pose'])
    def sampled_surfaces():
        if playback is not None:
            for receipt in playback['transitions']:
                frame=int(receipt['frame']);start,end=frame-1,frame+1
                params={k:torch.tensor(h['incam_'+k][start:end]) for k in ['body_pose','betas','global_orient','transl']}
                if 'incam_other_pose' in h.files:human.other_default_pose=torch.tensor(h['incam_other_pose'][start:end])
                with torch.no_grad():base=human(**params).numpy().astype(np.float64)
                path=surface_playback/f'transition_{frame:04d}.npz'
                if path.exists():
                    saved=np.load(path)
                    if not np.array_equal(saved['faces'],human.faces) or not np.array_equal(saved['source_frames'],[start,frame]):raise ValueError('Playback topology/frame mismatch')
                    fractions=saved['fractions'];offsets=saved['offsets']
                else:
                    if receipt['nodes']!=2:raise ValueError('Missing corrected playback path')
                    fractions=np.array([0.,1.]);offsets=sequence['offsets'][start:end]
                if fractions[0]!=0 or fractions[-1]!=1 or np.any(np.diff(fractions)<=0):raise ValueError('Invalid playback times')
                for first in range(0,len(fractions),4):
                    t=fractions[first:first+4];vertices=(1-t[:,None,None])*base[0]+t[:,None,None]*base[1]+offsets[first:first+4]
                    yield start+t,vertices
            return
        for start in ([selected_frame] if correction is not None else range(0,count,4)):
            end=start+1 if correction is not None else min(start+4,count)
            params={k:torch.tensor(h['incam_'+k][start:end]) for k in ['body_pose','betas','global_orient','transl']}
            if 'incam_other_pose' in h.files:human.other_default_pose=torch.tensor(h['incam_other_pose'][start:end])
            with torch.no_grad():vertices=human(**params).numpy()
            if correction is not None:
                if not np.array_equal(correction['faces'],human.faces) or not np.allclose(vertices[0],correction['reference_vertices'],atol=1e-6,rtol=0):raise ValueError('Correction does not match the exact source pose')
                vertices=vertices+correction['offset'][None]
            if sequence is not None:vertices=vertices+sequence['offsets'][start:end]
            yield np.arange(start,end),vertices
    for frame_ids,vertices in sampled_surfaces():
        vertices=vertices@rotation.T*scale+meta['camera_position']
        for k, world in enumerate(vertices):
            f=float(frame_ids[k]) if playback is not None else int(frame_ids[k])
            lo=int(np.floor(f));hi=min(lo+1,len(objects['position'])-1);t=f-lo
            d.mocap_pos[0]=(1-t)*objects['position'][lo]+t*objects['position'][hi]
            qa=objects['quaternion_wxyz'][lo];qb=objects['quaternion_wxyz'][hi];qb=qb if qa@qb>=0 else -qb
            d.mocap_quat[0]=(1-t)*qa+t*qb;d.mocap_quat[0]/=np.linalg.norm(d.mocap_quat[0])
            mujoco.mj_kinematics(m,d)
            contact_record=dict(frame=f,sole_gaps_m=[float('inf')]*2,digit_object_gaps_m={name:float('inf') for name in digits})
            world_lo,world_hi=world.min(0),world.max(0)
            for g in geoms:
                size=m.geom_size[g];kind=m.geom_type[g]
                # Conservative whole-surface broad phase. Preserve floor and
                # object distance measurements even when they are separated.
                name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or ''
                rotation_g=d.geom_xmat[g].reshape(3,3)
                if kind!=mujoco.mjtGeom.mjGEOM_PLANE and name not in ['collision_floor','v6_floor_slab'] and m.body_mocapid[m.geom_bodyid[g]]<0:
                    center=np.zeros(3)
                    if g in mesh_hulls:
                        bound_lo,bound_hi,_=mesh_hulls[g];center=(bound_lo+bound_hi)/2;extent=(bound_hi-bound_lo)/2
                    elif kind==mujoco.mjtGeom.mjGEOM_SPHERE:extent=np.full(3,size[0])
                    elif kind==mujoco.mjtGeom.mjGEOM_CYLINDER:extent=np.array([size[0],size[0],size[1]])
                    elif kind==mujoco.mjtGeom.mjGEOM_CAPSULE:extent=np.array([size[0],size[0],size[1]+size[0]])
                    else:extent=size
                    center=d.geom_xpos[g]+rotation_g@center;extent=np.abs(rotation_g)@extent+1e-8
                    if np.any(world_hi<center-extent) or np.any(world_lo>center+extent):continue
                v=(world-d.geom_xpos[g])@rotation_g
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
                    hit=triangle_cylinder_overlap(v[np.asarray(human.faces)],size[0],size[1])
                    if hit.any():
                        triangle_cylinder_hits.setdefault(name,[]).append(dict(frame=f,triangles=int(hit.sum()),example_faces=np.flatnonzero(hit)[:8].tolist()))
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
        if len(support_contacts)>=next_progress_sample:
            print('HUMAN_MESH_SAMPLE',len(support_contacts),'source_frame',f,flush=True)
            write(output/'human_scene_mesh_progress.json',dict(samples_checked=len(support_contacts),source_frame=float(f),complete=False))
            next_progress_sample=(len(support_contacts)//40+1)*40
    report=dict(source_folder=str(folder),input_sha256={name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in ['scene.xml','object_motion.npz','human_parameters.npz']},worst=worst,frames_with_intersections_by_geom=counts,unsupported_collision_geoms=skipped,
                scope='SMPL-X skin vertices versus analytic solids and convex mesh collision hulls; self-intersection and triangle-only crossings are not tested',audit_modified_parameters=False)
    # A parametric surface can change while pose/scene files remain identical.
    # Bind the audit to the actual geometry and world transform as well.
    for name in ['retarget_receipt.json', 'human_surface_model.npz', 'human_surface_settings.json']:
        path = folder / name
        if path.exists():
            report['input_sha256'][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    report['correction_sha256'] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in [surface_correction, surface_sequence] if path is not None}
    report.update(frames_checked=len(support_contacts),full_source_sequence_checked=playback is None and len(support_contacts)==len(h['incam_body_pose']),surface_correction=str(surface_correction or surface_sequence) if surface_correction or surface_sequence else None,penetration_tolerance_m=1e-8,playback_nodes_checked=playback is not None,playback_source=str(surface_playback) if surface_playback else None)
    report['triangle_box_interior_overlaps']=triangle_box_hits
    report['triangle_cylinder_interior_overlaps']=triangle_cylinder_hits
    report['scope']='Skin vertices versus analytic solids/convex mesh hulls, plus triangle-interior overlap against boxes and finite cylinders. Other curved solids and mesh hulls retain vertex-only tests. No continuous-time certificate.'
    write(output/'human_scene_mesh_audit.json',report)
    write(output/'human_support_contact_audit.json',dict(frames=support_contacts,scope='Sampled skin-vertex sole separation and digit-to-object distances. Distances alone do not certify a physically stable grasp.'))
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);g=p.add_mutually_exclusive_group();g.add_argument('--surface-correction',type=Path);g.add_argument('--surface-sequence',type=Path);p.add_argument('--surface-playback',type=Path);p.add_argument('--output-folder',type=Path);a=p.parse_args();run(a.folder.resolve(),a.surface_correction.resolve() if a.surface_correction else None,a.surface_sequence.resolve() if a.surface_sequence else None,a.surface_playback.resolve() if a.surface_playback else None,a.output_folder)
