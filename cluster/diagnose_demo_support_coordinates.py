"""Independent vertical-extents check of a registered motion and floor surfaces.

This does not fit or change motion. It distinguishes support registration errors
from native narrow-phase results using analytic primitive/compiled mesh bounds.
"""
import argparse
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
import trimesh


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','registration','room','destination'):p.add_argument(name,type=Path)
    a=p.parse_args()
    paths=[a.source/'scene.xml',a.source/'g1_motion.npz',a.source/'object_motion.npz',a.registration,a.room]
    hashes={str(x.resolve()):hashlib.sha256(x.read_bytes()).hexdigest() for x in paths}
    receipt=json.loads(a.registration.read_text())
    for x in paths[:3]:
        assert receipt['input_sha256'].get(str(x.resolve()),receipt['input_sha256'].get(str(x.absolute())))==hashes[str(x.resolve())]
    R=np.asarray(receipt['rigid_transform']['rotation']);t=np.asarray(receipt['rigid_transform']['translation'])
    m=mujoco.MjModel.from_xml_path(str(paths[0]));d=mujoco.MjData(m)
    motion=np.load(paths[1]);objects=np.load(paths[2]);scene=trimesh.load(a.room,force='scene',process=False)
    surfaces={}
    for node in ('floor','rubber_mat'):
        tr,key=scene.graph[node];v=trimesh.transform_points(scene.geometry[key].vertices,tr)
        surfaces[node]=dict(minimum=v.min(0).tolist(),maximum=v.max(0).tolist(),top_z_m=float(v[:,2].max()))
    frames=sorted(set([0,len(motion['qpos'])//2,len(motion['qpos'])-1]))
    rows=[]
    for frame in frames:
        d.qpos[:]=motion['qpos'][frame];mc=m.body_mocapid[m.body('demo_object').id]
        d.mocap_pos[mc]=objects['position'][frame];d.mocap_quat[mc]=objects['quaternion_wxyz'][frame];mujoco.mj_kinematics(m,d)
        for g in range(m.ngeom):
            body=m.body(int(m.geom_bodyid[g])).name
            if body!='demo_object' and not body.startswith(('left_ankle_roll','right_ankle_roll')):continue
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):continue
            center=R@d.geom_xpos[g]+t;rotation=R@d.geom_xmat[g].reshape(3,3);typ=m.geom_type[g];size=m.geom_size[g]
            if typ==mujoco.mjtGeom.mjGEOM_MESH:
                mid=m.geom_dataid[g];start=m.mesh_vertadr[mid];v=m.mesh_vert[start:start+m.mesh_vertnum[mid]]@rotation.T+center
                minimum=v.min(0);maximum=v.max(0)
            else:
                if typ==mujoco.mjtGeom.mjGEOM_BOX:extent=abs(rotation)@size
                elif typ==mujoco.mjtGeom.mjGEOM_SPHERE:extent=np.full(3,size[0])
                elif typ==mujoco.mjtGeom.mjGEOM_CYLINDER:extent=np.sqrt(np.maximum(0,1-rotation[:,2]**2))*size[0]+abs(rotation[:,2])*size[1]
                elif typ==mujoco.mjtGeom.mjGEOM_CAPSULE:extent=size[0]+abs(rotation[:,2])*size[1]
                else:raise ValueError(f'Unsupported geom {typ}')
                minimum=center-extent;maximum=center+extent
            gaps={}
            for name,s in surfaces.items():
                contained=bool(np.all(minimum[:2]>=np.array(s['minimum'])[:2]) and np.all(maximum[:2]<=np.array(s['maximum'])[:2]))
                gaps[name]=dict(footprint_inside_surface_aabb=contained,vertical_gap_m=float(minimum[2]-s['top_z_m']))
            rows.append(dict(frame=frame,geom=m.geom(g).name,body=body,type=int(typ),minimum=minimum.tolist(),maximum=maximum.tolist(),surface_gaps=gaps))
    for x in paths:assert hashlib.sha256(x.read_bytes()).hexdigest()==hashes[str(x.resolve())]
    a.destination.mkdir(parents=True,exist_ok=False)
    report=dict(complete=True,motion_modified=False,input_sha256=hashes,surfaces=surfaces,rows=rows,limitations=['Vertical gap only; surface AABB containment does not establish support on concave surfaces.','No dynamics or motion correction.'])
    (a.destination/'support_coordinates.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(complete=True,frames=frames,surfaces=surfaces,minimum_vertical_gap_m=min(v['vertical_gap_m'] for row in rows for v in row['surface_gaps'].values()))))


if __name__=='__main__':main()
