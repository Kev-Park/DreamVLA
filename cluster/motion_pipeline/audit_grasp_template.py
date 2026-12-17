"""Audit all native hand/object collisions in an inherited grasp template."""
import argparse,json
from pathlib import Path
import numpy as np
import mujoco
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
 result=dict(template_only=True,near_contact_gravity_test=h['grasp']['gravity_feasible'],native_hand_object_contacts=rows,
   penetrating_pairs=sum(x['gap_m'] < -1e-6 for x in rows),maximum_hand_object_penetration_m=max([0.]+[-x['gap_m'] for x in rows]),
   input_sha256={str(p):digest(p) for p in paths},accepted=False)
 a.output.expanduser().write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
