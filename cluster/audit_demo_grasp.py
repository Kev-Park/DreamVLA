"""Measure observed-contact-window grasp geometry without claiming force closure."""
import argparse,json
from pathlib import Path
import numpy as np,mujoco
from scipy.spatial.transform import Rotation
from fit_demo_dreamcontrol_hands import kin,write

def run(folder,start):
 m=mujoco.MjModel.from_xml_path(str(folder/'scene.xml'));m.opt.disableflags=0;d=mujoco.MjData(m);q=np.load(folder/'g1_motion.npz')['qpos'];obj=np.load(folder/'object_motion.npz');w=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'right_wrist_yaw_link');oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object');og=[g for g in range(m.ngeom) if m.geom_bodyid[g]==oid];groups={n:[] for n in ['thumb','index','middle']}
 for g in range(m.ngeom):
  name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[g])) or ''
  if m.geom_contype[g]:
   for n in groups:
    if 'right_hand_'+n in name:groups[n].append(g)
 receipt=folder/'wholebody_repair_audit.json';height=json.loads(receipt.read_text()).get('grasp_height_above_object_center_m',.04) if receipt.exists() else .075
 rows=[]
 for f in range(start,len(q)):
  d.qpos[:]=q[f];d.mocap_pos[0]=obj['position'][f];d.mocap_quat[0]=obj['quaternion_wxyz'][f];kin(m,d);grip=d.xpos[w]+d.xmat[w].reshape(3,3)@np.array([.15,.09,0]);target=obj['position'][f]+[0,0,height]
  gaps={n:float(min(mujoco.mj_geomDistance(m,d,g,h,1.,None) for g in gs for h in og)) for n,gs in groups.items()};rows.append(dict(frame=f,grip_target_error_m=float(np.linalg.norm(grip-target)),digit_gaps_m=gaps,three_digit_near_contact=all(-.0001<=v<=.002 for v in gaps.values())))
 report=dict(contact_start_frame=start,frames=len(rows),median_grip_target_error_cm=float(np.median([x['grip_target_error_m'] for x in rows])*100),max_grip_target_error_cm=max(x['grip_target_error_m'] for x in rows)*100,three_digit_near_contact_frames=sum(x['three_digit_near_contact'] for x in rows),digit_median_gap_cm={n:float(np.median([x['digit_gaps_m'][n] for x in rows])*100) for n in groups},samples=rows,force_closure_validated=False,scope='Geometric distances to current bottle meshes; contact proximity does not establish a stable dynamic grasp')
 write(folder/'grasp_geometry_audit.json',report);print(json.dumps({k:v for k,v in report.items() if k!='samples'}),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--contact-start',type=int,default=140);a=p.parse_args();run(a.folder,a.contact_start)
