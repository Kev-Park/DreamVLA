"""Build physical contact hypotheses from unchanged native collision surfaces."""
import argparse
import copy
import json
import itertools
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from .runtime import make_problem, kinematics
from .spec import load, digest
from cluster.audit_demo_manifold_grasp import evaluate


def vertices(m, d, gid):
    """Exact native convex-mesh vertices in world coordinates; no visual mesh substitution."""
    if m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
        local=np.asarray(list(itertools.product((-1.,1.),repeat=3)))*m.geom_size[gid]
        return local@d.geom_xmat[gid].reshape(3,3).T+d.geom_xpos[gid]
    if m.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
        raise ValueError(f'Expected native convex mesh: {m.geom(gid).name}')
    mid = m.geom_dataid[gid]; start = m.mesh_vertadr[mid]; count = m.mesh_vertnum[mid]
    return m.mesh_vert[start:start+count] @ d.geom_xmat[gid].reshape(3, 3).T + d.geom_xpos[gid]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('spec', type=Path); p.add_argument('registration', type=Path)
    p.add_argument('grasp_source', type=Path); p.add_argument('output', type=Path)
    p.add_argument('--grasp-frame', type=int, required=True)
    a=p.parse_args(); spec=load(a.spec); out=a.output.expanduser().resolve()
    out.mkdir(parents=True,exist_ok=False); problem=make_problem(spec,out)
    m=problem['opt']; d=mujoco.MjData(m); source=Path(spec['source'])
    reg=json.loads(a.registration.expanduser().read_text())['rigid_transform']
    R=np.asarray(reg['rotation']); t=np.asarray(reg['translation'])
    room=json.loads((source/'collision_scene_receipt.json').read_text())
    mapping={r['node']:r['geom_name'] for r in room['parametric_room_proxy_coverage'] if 'geom_name' in r}
    d.qpos[:]=problem['Q'][0];kinematics(m,d)
    surfaces={}
    for name in ('floor','rubber_mat','tabletop'):
        points=vertices(m,d,m.geom(mapping[name]).id)@R.T+t
        hull=ConvexHull(points); plane=max(hull.equations,key=lambda x:x[2])
        if plane[2]<.999: raise ValueError(f'Support surface is not horizontal in registered scene: {name}')
        face=points[np.abs(points@plane[:3]+plane[3])<1e-5]
        surfaces[name]=dict(geom=mapping[name],normal=plane[:3].tolist(),point=face.mean(0).tolist(),
                            polygon=face.tolist(),bounds_xy=[face[:,:2].min(0).tolist(),face[:,:2].max(0).tolist()])
    feet=[]
    # Use the actual sole collider's lower face, not the ankle frame origin.
    for side in ('left','right'):
        body=side+'_ankle_roll_link';bid=m.body(body).id;gid=m.geom(body).id
        world=vertices(m,d,gid)
        local=(world-d.xpos[bid])@d.xmat[bid].reshape(3,3)
        hull=ConvexHull(local)
        # Select an actual supporting triangle, not an almost-planar cloud whose
        # tiny mesh deviations make exact coplanarity constraints inconsistent.
        choices=[i for i,e in enumerate(hull.equations) if e[2]<-.99]
        if not choices:raise ValueError('Sole requires an explicit non-flat support model')
        area=lambda i:np.linalg.norm(np.cross(local[hull.simplices[i,1]]-local[hull.simplices[i,0]],
                                              local[hull.simplices[i,2]]-local[hull.simplices[i,0]]))
        selected=max(choices,key=area);plane=hull.equations[selected]
        face=local[hull.simplices[selected]]
        registered=(face@d.xmat[bid].reshape(3,3).T+d.xpos[bid])@R.T+t
        normal=R@d.xmat[bid].reshape(3,3)@plane[:3]
        align=Rotation.align_vectors(np.array([[0.,0.,-1.]]),normal[None])[0].as_matrix()
        center=registered.mean(0)
        registered=(registered-center)@align.T+center
        candidates=[]
        for name in ('floor','rubber_mat'):
            s=surfaces[name];lo,hi=np.asarray(s['bounds_xy'])
            polygon=ConvexHull(np.asarray(s['polygon'])[:,:2]).equations
            if np.all(registered[:,:2]@polygon[:,:2].T+polygon[:,2]<=-1e-4):
                candidates.append((s['point'][2],name))
        if not candidates:raise ValueError('Initial sole straddles unsupported surface boundaries')
        height,surface=max(candidates)
        targets=registered.copy();targets[:,2]=height
        feet.append(dict(body=body,geom=m.geom(gid).name,local_points=face.tolist(),
                         surface=surface,initial_targets=targets.tolist(),
                         sole_supporting_plane_local=plane.tolist(),alignment_rotation=align.tolist(),
                         vertical_correction_m=(height-registered[:,2]).tolist()))
    # Recompute the earlier contact manifold on the CURRENT geometry, at the old
    # isolated grasp pose. Later edited object paths are not used to invent points.
    old=a.grasp_source.expanduser();om=mujoco.MjModel.from_xml_path(str(old/'scene.xml'))
    oq=np.load(old/'g1_motion.npz')['qpos'][a.grasp_frame]
    oo=dict(np.load(old/'object_motion.npz'));q=problem['Q'][0].copy()
    for j in range(om.njnt):
        width=7 if om.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE else 1
        name=om.joint(j).name
        nj=m.joint(name).id if name else int(m.body_jntadr[m.body(om.body(om.jnt_bodyid[j]).name).id])
        q[m.jnt_qposadr[nj]:m.jnt_qposadr[nj]+width]=oq[om.jnt_qposadr[j]:om.jnt_qposadr[j]+width]
    oid=m.body(spec['object_body']).id;oa=m.jnt_qposadr[m.joint('motion_pipeline_object_free').id]
    q[oa:oa+3]=oo['position'][a.grasp_frame];q[oa+3:oa+7]=oo['quaternion_wxyz'][a.grasp_frame]
    d.qpos[:]=q;m.opt.gravity[:]=R.T@np.array([0.,0.,-9.81]);kinematics(m,d)
    grasp=evaluate(m,d,oid);contacts=[]
    for c in grasp['contacts']:
        bid=m.body(c['robot_body']).id;point=np.asarray(c['point']);normal=np.asarray(c['normal'])
        hand_point=point-normal*c['gap_m']
        object_point=(point-d.xpos[oid])@d.xmat[oid].reshape(3,3)
        inward=normal@d.xmat[oid].reshape(3,3)
        points=(vertices(m,d,m.geom(c['object_geom']).id)-d.xpos[oid])@d.xmat[oid].reshape(3,3)
        planes=ConvexHull(points).equations
        candidates=[i for i,e in enumerate(planes) if abs(e[:3]@object_point+e[3])<1e-5]
        if not candidates:raise ValueError('No native support face at verified grasp point')
        face=planes[min(candidates,key=lambda i:planes[i,:3]@inward)]
        center=object_point-face[:3]*(face[:3]@object_point+face[3])
        tangent=np.cross(face[:3],[0,0,1] if abs(face[2])<.9 else [1,0,0]);tangent/=np.linalg.norm(tangent)
        bitangent=np.cross(face[:3],tangent)
        face_points=points[np.abs(points@face[:3]+face[3])<1e-5]
        uv=(face_points-center)@np.stack([tangent,bitangent],axis=1)
        contacts.append(dict(body=c['robot_body'],object_geom=c['object_geom'],
            robot_local_point=((hand_point-d.xpos[bid])@d.xmat[bid].reshape(3,3)).tolist(),
            object_local_point=object_point.tolist(),object_local_normal=inward.tolist(),gap_m=c['gap_m'],
            patch=dict(center=center.tolist(),tangent=tangent.tolist(),bitangent=bitangent.tolist(),
                       inward_normal=(-face[:3]).tolist(),hull_planes=planes.tolist(),
                       uv_bounds_m=[uv.min(0).tolist(),uv.max(0).tolist()],
                       region_provenance='Full unchanged native support face containing the verified source grasp point')))
    # Exact independent rigid-object dynamics body, preserving its inertial frame.
    root=ET.parse(out/'optimization_scene.xml').getroot();world=root.find('worldbody')
    obj=copy.deepcopy(next(b for b in world.findall('body') if b.get('name')==spec['object_body']))
    for element in list(world):world.remove(element)
    world.append(obj)
    for tag in ('contact','equality','sensor','actuator','keyframe'):
        element=root.find(tag)
        if element is not None:root.remove(element)
    path=out/'dynamics_object.xml';ET.ElementTree(root).write(path,encoding='unicode')
    isolated=mujoco.MjModel.from_xml_path(str(path))
    assert isolated.nq==7 and abs(isolated.body_mass.sum()-m.body_mass[oid])<1e-9
    object_vertices=[]
    for gid in range(m.ngeom):
        if m.geom_bodyid[gid]==oid and m.geom_contype[gid]:
            object_vertices.extend((vertices(m,d,gid)-d.xpos[oid])@d.xmat[oid].reshape(3,3))
    ov=np.asarray(object_vertices);hull=ConvexHull(ov)
    choices=[i for i,e in enumerate(hull.equations) if e[2]<-.99]
    if not choices:raise ValueError('Object requires non-flat support modeling')
    area=lambda i:np.linalg.norm(np.cross(ov[hull.simplices[i,1]]-ov[hull.simplices[i,0]],
                                          ov[hull.simplices[i,2]]-ov[hull.simplices[i,0]]))
    bottom=ov[hull.simplices[max(choices,key=area)]]
    report=dict(source_sha256=problem['hashes'],registration_sha256=digest(a.registration.expanduser()),
        grasp_source_sha256={str((old/n).resolve()):digest(old/n) for n in ('scene.xml','g1_motion.npz','object_motion.npz')},
        registration=reg,surfaces=surfaces,feet=feet,grasp=grasp,grasp_contacts=contacts,object_bottom_points=bottom.tolist(),
        grasp_template_frame=a.grasp_frame,object_body=spec['object_body'],object_mass_kg=float(m.body_mass[oid]),
        accepted=False,trajectory_solved=False,limitations=['Physical hypotheses require source and dynamic trajectory validation.',
          'Static support test does not establish joint-torque feasibility or collision-free posture.'])
    (out/'contact_hypothesis.json').write_text(json.dumps(report,indent=2))
    np.savez(out/'grasp_template.npz',qpos=q,object_address=oa)
    (out/'object_spec.json').write_text(json.dumps(dict(name='observed_object',mjcf=str(path),joints=[]),indent=2))
    print(json.dumps(dict(grasp_contacts=len(contacts),gravity_feasible=grasp['gravity_feasible'],
        feet=[dict(body=f['body'],surface=f['surface'],points=len(f['local_points']),vertical_correction_m=f['vertical_correction_m']) for f in feet],
        surfaces={n:s['point'] for n,s in surfaces.items()})),flush=True)
    if not grasp['gravity_feasible']:raise ValueError('Current-geometry grasp hypothesis failed registered-gravity check')


if __name__=='__main__':main()

