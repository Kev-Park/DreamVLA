"""Audit all native hand/object collisions in an inherited grasp template."""
import argparse,json
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial import ConvexHull
from .spec import digest

def main():
 p=argparse.ArgumentParser();p.add_argument('contacts',type=Path);p.add_argument('output',type=Path);a=p.parse_args();folder=a.contacts.expanduser()
 paths=[folder/'optimization_scene.xml',folder/'grasp_template.npz',folder/'contact_hypothesis.json'];h=json.loads(paths[2].read_text())
 m=mujoco.MjModel.from_xml_path(str(paths[0]));d=mujoco.MjData(m);d.qpos[:]=np.load(paths[1])['qpos'];m.opt.disableflags=0;mujoco.mj_forward(m,d)
 oid=m.body(h['object_body']).id;rows=[]
 for c in d.contact:
  ga,gb=int(c.geom1),int(c.geom2);ba,bb=int(m.geom_bodyid[ga]),int(m.geom_bodyid[gb])
  if ba!=oid and bb!=oid:continue
  rb=bb if ba==oid else ba;name=m.body(rb).name
  if 'hand' not in name and 'wrist' not in name:continue
  rows.append(dict(pair=[m.geom(ga).name,m.geom(gb).name],robot_body=name,gap_m=float(c.dist)))
 rows.sort(key=lambda x:x['gap_m'])
 # A contact target must lie on the actual finger surface, not merely on
 # the object surface or midway across an expanded-margin contact gap.
 target_rows=[]
 for contact in h['grasp_contacts']:
  bid=m.body(contact['body']).id
  point=d.xpos[bid]+d.xmat[bid].reshape(3,3)@np.asarray(contact['robot_local_point'])
  distances=[]
  for gid in np.flatnonzero((m.geom_bodyid==bid)&(m.geom_contype!=0)):
   local=d.geom_xmat[gid].reshape(3,3).T@(point-d.geom_xpos[gid])
   if m.geom_type[gid]==mujoco.mjtGeom.mjGEOM_MESH:
    mid=m.geom_dataid[gid];start=m.mesh_vertadr[mid];count=m.mesh_vertnum[mid]
    planes=ConvexHull(m.mesh_vert[start:start+count]).equations
    signed=float(np.max(planes[:,:3]@local+planes[:,3]))
   elif m.geom_type[gid]==mujoco.mjtGeom.mjGEOM_BOX:
    delta=np.abs(local)-m.geom_size[gid]
    signed=float(np.linalg.norm(np.maximum(delta,0))+min(float(delta.max()),0))
   else:
    raise ValueError(f'Unsupported finger geometry: {m.geom(gid).name}')
   distances.append(dict(geom=m.geom(gid).name,convex_halfspace_residual_m=signed))
  if not distances:raise ValueError(f'No collision geometry for {contact["body"]}')
  target_rows.append(dict(body=contact['body'],object_geom=contact['object_geom'],
    surface_residual_m=min(abs(x['convex_halfspace_residual_m']) for x in distances),
    deepest_same_body_interior_m=max([0.]+[-x['convex_halfspace_residual_m'] for x in distances]),
    geom_checks=distances))
 result=dict(template_only=True,near_contact_gravity_test=h['grasp']['gravity_feasible'],native_hand_object_contacts=rows,
   penetrating_pairs=sum(x['gap_m'] < -1e-6 for x in rows),maximum_hand_object_penetration_m=max([0.]+[-x['gap_m'] for x in rows]),
   finger_target_surface_checks=target_rows,
   maximum_finger_target_surface_residual_m=max(x['surface_residual_m'] for x in target_rows),
   input_sha256={str(p):digest(p) for p in paths},accepted=False)
 a.output.expanduser().write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
