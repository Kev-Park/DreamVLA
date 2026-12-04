"""Audit recovered human capsules against the reconstructed scene and object."""
import argparse,json,tempfile,shutil
from pathlib import Path
import numpy as np,mujoco
from scipy.spatial.transform import Rotation
from refine_demo_human_collisions import proxy_model,PARTS
from fit_demo_dreamcontrol_hands import kin,write

def run(folder):
 meta=json.loads((folder/'retarget_receipt.json').read_text());scale=meta['human_to_robot_scale'];h=np.load(folder/'human_parameters.npz');o=np.load(folder/'object_motion.npz');world=h['incam_joints_smpl24']@np.array(meta['camera_to_robotworld_rotation']).T*scale+np.array(meta['camera_position'])
 with tempfile.TemporaryDirectory(prefix='human_audit_',dir=folder) as temp:
  p=Path(temp);shutil.copy2(folder/'scene.xml',p/'scene.xml');(p/'environment').symlink_to((folder/'environment').resolve(),target_is_directory=True);m,human=proxy_model(p,scale);m.opt.disableflags=0;d=mujoco.MjData(m);lookup={g:i for i,g in enumerate(human)};mids=[m.body_mocapid[m.geom_bodyid[g]] for g in human];oid=m.body_mocapid[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object')];worst={};bad=0
  for f,joints in enumerate(world):
   for i,(_,u,v,radius) in enumerate(PARTS):
    start,end=joints[u],joints[v];direction=end-start;length=np.linalg.norm(direction);unit=direction/max(length,1e-8);axis=np.cross([0,0,1],unit)
    if np.linalg.norm(axis)<1e-8:quat=[1,0,0,0] if unit[2]>=0 else [0,1,0,0]
    else:quat=Rotation.from_rotvec(axis/np.linalg.norm(axis)*np.arccos(np.clip(unit[2],-1,1))).as_quat()[[3,0,1,2]]
    d.mocap_pos[mids[i]]=(start+end)/2;d.mocap_quat[mids[i]]=quat;m.geom_size[human[i],1]=length/2;m.geom_rbound[human[i]]=length/2+radius*scale
   d.mocap_pos[oid]=o['position'][f];d.mocap_quat[oid]=o['quaternion_wxyz'][f];kin(m,d);failed=False
   for c in d.contact:
    if c.dist>=-.0001 or (c.geom1 not in lookup and c.geom2 not in lookup):continue
    if c.geom1 in lookup and c.geom2 in lookup and {lookup[c.geom1],lookup[c.geom2]}=={6,9}:
     fractions=[]
     for i in [6,9]:
      _,u,v,_=PARTS[i];axis=joints[v]-joints[u];fractions.append(np.dot(c.pos-joints[u],axis)/max(axis@axis,1e-9))
     if max(fractions)<.15:continue
    failed=True;key=' / '.join(mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,int(g)) or str(g) for g in [c.geom1,c.geom2])
    if -c.dist>worst.get(key,{}).get('depth_m',0):worst[key]=dict(depth_m=-float(c.dist),frame=f)
   bad+=int(failed)
 report=dict(frames=len(world),frames_over_01mm=bad,max_penetration_m=max((x['depth_m'] for x in worst.values()),default=0),worst_pairs=worst,scope='Recovered human anatomical capsules, original anatomical adjacency exclusions; stored frames only, not skin-level certification',human_parameters_modified=False)
 write(folder/'human_proxy_audit.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args();run(a.folder)
