"""Native-manifold support diagnostic including analytic cylinder/sphere/capsule surfaces.

Separate revision while legacy contact diagnostics remain in active fitting jobs.
No trajectory edits; near-contact support does not certify dynamic execution.
"""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull


def evaluate(model, data, oid):
    obj = set(np.flatnonzero((model.geom_bodyid == oid) & (model.geom_contype != 0)).tolist())
    hand = {g for g in range(model.ngeom) if '_hand_' in model.body(int(model.geom_bodyid[g])).name and model.geom_contype[g]}
    margins = model.geom_margin.copy()
    flags = model.opt.disableflags
    try:
        model.geom_margin[list(obj | hand)] = .001
        model.opt.disableflags = 0
        mujoco.mj_forward(model, data)
        native = [(int(c.geom1), int(c.geom2), float(c.dist), c.pos.copy(), c.frame[:3].copy()) for c in data.contact]
    finally:
        model.geom_margin[:] = margins
        model.opt.disableflags = flags
    hulls = {}
    def signed(point, g):
        x = data.geom_xmat[g].reshape(3,3).T @ (point-data.geom_xpos[g])
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            q = np.abs(x)-model.geom_size[g]
            return float(np.linalg.norm(np.maximum(q,0))+min(float(q.max()),0))
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            q = np.array([np.linalg.norm(x[:2])-model.geom_size[g,0], abs(x[2])-model.geom_size[g,1]])
            return float(np.linalg.norm(np.maximum(q,0))+min(float(q.max()),0))
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
            return float(np.linalg.norm(x)-model.geom_size[g,0])
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            x = x.copy(); x[2] -= np.clip(x[2],-model.geom_size[g,1],model.geom_size[g,1])
            return float(np.linalg.norm(x)-model.geom_size[g,0])
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError('Unsupported object collision primitive')
        mid = int(model.geom_dataid[g])
        if mid not in hulls:
            start,count = int(model.mesh_vertadr[mid]),int(model.mesh_vertnum[mid])
            hulls[mid] = ConvexHull(model.mesh_vert[start:start+count]).equations
        planes = hulls[mid]
        return float(np.max(planes[:,:3]@x+planes[:,3]))
    columns, sides, contacts, rejected = [], [], [], []
    for first,second,gap,center,axis in native:
        if first in hand and second in obj:
            g,h,normal = first,second,axis
        elif second in hand and first in obj:
            g,h,normal = second,first,-axis
        else:
            continue
        if not -1e-7 <= gap < .001:
            rejected.append(dict(reason='penetration_or_outside_threshold',gap_m=gap))
            continue
        point = center+normal*gap/2
        residual = abs(signed(point,h))
        if residual > 1e-5 or any(signed(point-normal*2e-5,p)<-1e-7 for p in obj) or not any(signed(point+normal*2e-5,p)<=1e-7 for p in obj):
            rejected.append(dict(reason='not_verified_exterior_contact',surface_residual_m=residual,gap_m=gap))
            continue
        t = np.cross(normal,[0,0,1] if abs(normal[2])<.9 else [1,0,0]);t /= np.linalg.norm(t)
        u = np.cross(normal,t)
        mu = min(.5,float(model.geom_friction[g,0]),float(model.geom_friction[h,0]))
        name = model.body(int(model.geom_bodyid[g])).name
        side = 0 if name.startswith('left_') else 1
        for tangent in (t,-t,u,-u):
            force = normal+mu*tangent
            columns.append(np.r_[force,np.cross(point-data.xipos[oid],force)]);sides.append(side)
        contacts.append(dict(robot_body=name,object_geom=model.geom(h).name,gap_m=gap,
                             point=point.tolist(),normal=normal.tolist(),surface_residual_m=residual))
    supported = False
    if columns:
        W = np.array(columns).T
        caps = np.array([[float(s==side) for s in sides] for side in (0,1)])
        result = linprog(np.ones(len(columns)),A_ub=caps,b_ub=[50.,50.],A_eq=W,
                         b_eq=np.r_[-model.body_mass[oid]*model.opt.gravity,[0.,0.,0.]],bounds=(0,None),method='highs')
        supported = bool(result.success)
    return dict(gravity_feasible=supported,contacts=contacts,rejected=rejected,object_mass_kg=float(model.body_mass[oid]),
                diagnostic_only=True,friction_cap=.5,force_cap_per_hand_N=50.,near_contact_threshold_m=.001,
                limitations=['Expanded-margin near contacts do not establish actual loaded contact.',
                             'Native collider manifold and convex object surfaces; no force-control or dynamics certification.'])


def controls():
    from audit_demo_manifold_grasp import controls as box_controls
    rows=box_controls()
    for shape in ('cylinder','sphere','capsule'):
        for opposed in (True,False):
            positions=[(-.0605,0),(.0605,0)] if opposed else [(.0605,-.025),(.0605,.025)]
            hands=''.join(f'<body name="right_hand_tip{i}" pos="{x} 0 {z}"><geom type="sphere" size=".01" friction=".5 .01 .001"/></body>' for i,(x,z) in enumerate(positions))
            xml=f'<mujoco><worldbody><body name="object"><freejoint/><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/><geom type="{shape}" size=".05 .05" friction=".5 .01 .001"/></body>{hands}</worldbody></mujoco>'
            m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m)
            row=evaluate(m,d,m.body('object').id)
            assert row['gravity_feasible']==opposed,(shape,opposed,row)
            rows.append(dict(object_shape=shape,opposed=opposed,contacts=len(row['contacts']),gravity_feasible=row['gravity_feasible']))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
    p.add_argument('--frame',type=int,required=True)
    p.add_argument('--pose-file',type=Path,help='Optional single-qpos candidate; source trajectory remains unchanged')
    a=p.parse_args();checks=controls()
    paths=[a.source/f for f in ('scene.xml','g1_motion.npz','object_motion.npz')]
    hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths+([a.pose_file] if a.pose_file else [])}
    m=mujoco.MjModel.from_xml_path(str(paths[0]));d=mujoco.MjData(m)
    motion=np.load(paths[1]);objects=np.load(paths[2]);oid=m.body('demo_object').id;mc=int(m.body_mocapid[oid])
    d.qpos[:]=motion['qpos'][a.frame];d.mocap_pos[mc]=objects['position'][a.frame];d.mocap_quat[mc]=objects['quaternion_wxyz'][a.frame]
    if a.pose_file:
        candidate=np.load(a.pose_file)
        assert candidate['qpos'].shape==(m.nq,) and int(candidate['source_frame'])==a.frame
        d.qpos[:]=candidate['qpos']
    report=evaluate(m,d,oid)
    for p,h in hashes.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    report.update(complete=True,frame=a.frame,controls=checks,input_sha256=hashes,motion_modified=False,pose_override=bool(a.pose_file))
    a.destination.mkdir(parents=True,exist_ok=False)
    (a.destination/'manifold_grasp.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ('contacts','rejected','input_sha256')}),flush=True)


if __name__=='__main__':
    main()
