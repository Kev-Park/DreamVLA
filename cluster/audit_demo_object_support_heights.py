"""Report registered object/floor and tabletop heights; no support certification."""
import argparse,hashlib,itertools,json
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from fit_demo_dreamcontrol_hands import kin

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('source','registration','guide','output'):p.add_argument(name,type=Path)
 a=p.parse_args();paths=[a.source/'scene.xml',a.source/'g1_motion.npz',a.source/'collision_scene_receipt.json',a.registration,a.guide,Path(__file__)]
 hashes={str(f.resolve()):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
 m=mujoco.MjModel.from_xml_path(str(paths[0]));d=mujoco.MjData(m);d.qpos[:]=np.load(paths[1])['qpos'][0];kin(m,d)
 proof=json.loads(paths[2].read_text());reg=json.loads(a.registration.read_text());R=np.asarray(reg['rigid_transform']['rotation']);t=np.asarray(reg['rigid_transform']['translation'])
 supports={}
 for node in ('floor','tabletop'):
  row=next(r for r in proof['parametric_room_proxy_coverage'] if r['node']==node and r['status']=='convex_proxy')
  g=m.geom(row['geom_name']).id;mesh=m.geom_dataid[g];start=m.mesh_vertadr[mesh]
  vertices=(m.mesh_vert[start:start+m.mesh_vertnum[mesh]]@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g])@R.T+t
  supports[node]=dict(top_z_m=float(vertices[:,2].max()),xy_min=vertices[:,:2].min(0).tolist(),xy_max=vertices[:,:2].max(0).tolist())
 corners=np.asarray(list(itertools.product((-1.,1.),repeat=3)));parts=[]
 for g in np.flatnonzero(m.geom_bodyid==m.body('demo_object').id):
  if m.geom_group[g]>2 or m.geom_rgba[g,3]<=0:continue
  assert m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX
  parts.append((corners*m.geom_size[g])@Rotation.from_quat(m.geom_quat[g][[1,2,3,0]]).as_matrix().T+m.geom_pos[g])
 local=np.concatenate(parts);o=np.load(a.guide);rows=[]
 for f,(position,quat) in enumerate(zip(o['position'],o['quaternion_wxyz'])):
  vertices=(local@Rotation.from_quat(quat[[1,2,3,0]]).as_matrix().T+position)@R.T+t
  rows.append(dict(frame=f,bottom_above_floor_m=float(vertices[:,2].min()-supports['floor']['top_z_m']),bottom_above_table_m=float(vertices[:,2].min()-supports['tabletop']['top_z_m']),world_center=(position@R.T+t).tolist()))
 a.output.write_text(json.dumps(dict(complete=True,input_sha256=hashes,supports=supports,rows=rows,limitations=['Vertical heights only, not support overlap, contact forces or stability. Compare carrying intervals to video.']),indent=2))
 print(json.dumps([r for r in rows if r['frame']%30==0]))
if __name__=='__main__':main()
