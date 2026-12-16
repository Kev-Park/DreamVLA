"""Add read-only room collision proxies to a fitting model in memory."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
import trimesh


def build(scene_xml, room_glb, registration, qposes, mutable_names, *, native_contacts=False):
    original=mujoco.MjModel.from_xml_path(str(scene_xml));data=mujoco.MjData(original)
    receipt=json.loads(Path(registration).read_text());assert receipt['complete'] and not receipt['motion_modified']
    rotation=np.asarray(receipt['rigid_transform']['rotation']);translation=np.asarray(receipt['rigid_transform']['translation'])
    assert np.allclose(rotation.T@rotation,np.eye(3),atol=1e-7)
    pelvis=original.body('pelvis').id;centers=[];radius=0.
    for name in mutable_names:
        g=original.geom(name).id;b=int(original.geom_bodyid[g]);reach=float(np.linalg.norm(original.geom_pos[g])+original.geom_rbound[g])
        while b!=pelvis:
            assert b>0,'Mutable geometry must descend from pelvis'
            reach+=float(np.linalg.norm(original.body_pos[b]))
            for j in range(original.body_jntadr[b],original.body_jntadr[b]+original.body_jntnum[b]):
                assert original.jnt_type[j]!=mujoco.mjtJoint.mjJNT_SLIDE,'Reach bound must include sliding joints'
            b=int(original.body_parentid[b])
        radius=max(radius,reach)
    for q in qposes:
        data.qpos[:]=q;mujoco.mj_kinematics(original,data);centers.append(data.xpos[pelvis].copy())
    lower=np.min(centers,axis=0)-radius-.02;upper=np.max(centers,axis=0)+radius+.02
    tree=ET.parse(scene_xml);root=tree.getroot();world=root.find('worldbody');asset=root.find('asset')
    if asset is None:asset=ET.SubElement(root,'asset')
    scene=trimesh.load(room_glb,force='scene',process=False);coverage=[];names=[];minimum=[];maximum=[]
    for node in scene.graph.nodes_geometry:
        transform,key=scene.graph[node];world_points=trimesh.transform_points(scene.geometry[key].vertices,transform)
        points=(world_points-translation)@rotation;record=dict(node=node)
        if node=='task_bottle' or node.startswith('crate_'):
            record['status']='excluded_frozen_task_object_replaced_by_moving_object'
        elif not np.isfinite(points).all() or not len(points):raise ValueError(f'Invalid static geometry: {node}')
        elif np.any(points.max(axis=0)<lower) or np.any(points.min(axis=0)>upper):
            record['status']='outside_full_mutable_reach_bound'
        else:
            hull=ConvexHull(points);vertices=points[hull.vertices];name=f'fit_room_hull_{len(names)}'
            assert root.find(f".//geom[@name='{name}']") is None
            ET.SubElement(asset,'mesh',name=name,vertex=' '.join(format(float(v),'.17g') for v in vertices.ravel()))
            mask='1' if native_contacts else '0'
            ET.SubElement(world,'geom',name=name,type='mesh',mesh=name,contype=mask,conaffinity=mask,density='0')
            names.append(name);minimum.append(vertices.min(axis=0));maximum.append(vertices.max(axis=0));record.update(status='convex_proxy',geom_name=name)
        coverage.append(record)
    model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    # The source XML is kinematic and disables constraints. Recompilation must
    # retain the fitter's explicit collision-enabled mode, not the XML flag.
    model.opt.disableflags=0
    assert model.nq==original.nq and model.nv==original.nv
    # MuJoCo groups world geoms before child-body geoms, so appended world
    # proxies can renumber originals. Preserve identity through names.
    mapping={g:model.geom(original.geom(g).name).id for g in range(original.ngeom)}
    assert all(model.body(original.body(b).name).id==b for b in range(1,original.nbody))
    return model,dict(ids=np.array([model.geom(n).id for n in names]),minimum=np.array(minimum),maximum=np.array(maximum),
                      source_xml=ET.tostring(root,encoding='unicode'),
                      original_geom_ids=mapping,
                      coverage=coverage,native_contacts=native_contacts,mutable_reach_radius_m=radius,source_bounds=[lower.tolist(),upper.tolist()],
                      limitations=['Per-part convex proxies may fill concavities','Only valid while root trajectory and kinematic tree remain unchanged'])


def penalties(model,data,mutable,room,margin=.00002):
    result={}
    for g in mutable:
        center=data.geom_xpos[g];radius=model.geom_rbound[g]+margin
        nearby=np.flatnonzero(np.all(room['maximum']>=center-radius,axis=1)&np.all(room['minimum']<=center+radius,axis=1))
        value=0.
        for i in nearby:
            gap=float(mujoco.mj_geomDistance(model,data,g,int(room['ids'][i]),.02,None))
            if not np.isfinite(gap):raise ValueError('Nonfinite room distance')
            value=max(value,margin-gap)
        result[g]=value
    return result
