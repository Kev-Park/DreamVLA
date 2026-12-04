"""Independent sampled digit-to-crate distances; does not certify force closure."""
import argparse,json
from pathlib import Path
import numpy as np
import mujoco
from fit_demo_dreamcontrol_hands import kin,write

def run(folder,stride,only_frame=None):
 m=mujoco.MjModel.from_xml_path(str(folder/'scene.xml'));d=mujoco.MjData(m);motion=np.load(folder/'g1_motion.npz');obj=np.load(folder/'object_motion.npz');settings=json.loads((folder/'manual_path_edits.json').read_text());oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object')
 boxes=[g for g in range(m.ngeom) if m.geom_bodyid[g]==oid and m.geom_contype[g] and m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX];samples={}
 for side in ['left','right']:
  for digit in ['thumb','index','middle']:
   parts=[]
   for g in range(m.ngeom):
    name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[g])) or ''
    if not name.startswith(side+'_hand_'+digit) or not m.geom_contype[g]:continue
    if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
     mid=m.geom_dataid[g];v=m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]];parts.append((g,v.copy()))
    elif m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX:
     size=m.geom_size[g];grid=np.linspace(-1,1,9);v=np.array(np.meshgrid(grid,grid,grid)).reshape(3,-1).T;v=v[np.max(np.abs(v),axis=1)==1]*size;parts.append((g,v))
   samples[side+'_'+digit]=parts
 rows=[]
 for f in ([only_frame] if only_frame is not None else range(settings['contact_frame'],len(motion['qpos']),stride)):
  d.qpos[:]=motion['qpos'][f];d.mocap_pos[0]=obj['position'][f];d.mocap_quat[0]=obj['quaternion_wxyz'][f];kin(m,d);row={'frame':f,'digits':{}}
  for key,parts in samples.items():
   points=np.concatenate([v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g] for g,v in parts]);dist=[]
   for g in boxes:
    local=(points-d.geom_xpos[g])@d.geom_xmat[g].reshape(3,3);z=np.abs(local)-m.geom_size[g];dist.append(np.linalg.norm(np.maximum(z,0),axis=1)+np.minimum(z.max(1),0))
   signed=np.min(dist,axis=0);row['digits'][key]={'nearest_surface_gap_m':float(np.min(np.abs(signed))),'max_sampled_penetration_m':float(max(0,-signed.min()))}
  rows.append(row)
 write(folder/'crate_digit_contact_audit.json',dict(stride=stride,frames=rows,scope='Collision-mesh vertices and box surface grid against actual crate boxes; sampled distances, not continuous contact or force-closure certification.'))
 print(json.dumps(dict(frames=len(rows),max_digit_gap_m=max(v['nearest_surface_gap_m'] for row in rows for v in row['digits'].values()),max_sampled_penetration_m=max(v['max_sampled_penetration_m'] for row in rows for v in row['digits'].values()))),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--stride',type=int,default=1);p.add_argument('--frame',type=int);a=p.parse_args();run(a.folder,a.stride,a.frame)
