"""Inspect native signed-distance cutoff and witness behavior on a saved state."""
import argparse,json
from pathlib import Path
import numpy as np
import mujoco
from .runtime import upstream
from .native_separation import set_native_state

def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args();root=a.root.expanduser();upstream()
 from anyto.robot import Robot
 h=json.loads((root/'contact_hypothesis_v4/contact_hypothesis.json').read_text())
 robot=Robot(root/'embodiment/robot_spec.json',symmetrize=False,use_limit_overrides=False)
 m=mujoco.MjModel.from_xml_path(str(root/'contact_hypothesis_v4/optimization_scene.xml'));d=mujoco.MjData(m)
 saved=dict(np.load(root/'contact_clearance_07/optimizer_state.npz'))
 for key in ('robot','object'):saved[key][3:7,0]/=np.linalg.norm(saved[key][3:7,0])
 set_native_state(m,d,robot,saved['robot'][:,0],saved['object'][:,0],h['registration'])
 m.opt.disableflags=0;mujoco.mj_forward(m,d)
 rows=[]
 for names in [('fit_room_hull_73','right_ankle_pitch_link'),('fit_room_hull_73','left_knee_link'),('fit_room_hull_73','v4_geom_108'),('dc_geom_120','v4_geom_109')]:
  ids=[m.geom(n).id for n in names];row=dict(pair=names,types=[int(m.geom_type[g]) for g in ids],queries=[])
  for cutoff in (.005,.02,.1,1.,100.):
   w=np.zeros(6);gap=mujoco.mj_geomDistance(m,d,*ids,cutoff,w)
   row['queries'].append(dict(cutoff=cutoff,gap=float(gap),witness=w.tolist()))
  row['native_contacts']=[float(c.dist) for c in d.contact if {int(c.geom1),int(c.geom2)}==set(ids)]
  rows.append(row)
 a.output.expanduser().write_text(json.dumps(rows,indent=2));print(json.dumps(rows),flush=True)
if __name__=='__main__':main()
