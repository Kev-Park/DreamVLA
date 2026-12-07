"""Independent dense collision/continuity audit of exported reconstruction files."""
import argparse,json
from pathlib import Path
import mujoco,numpy as np
from fit_demo_dreamcontrol_hands import kin,belongs,write
from prepare_demo_crate_placement import object_scene_distances
from demo_box_separation import stable_contacts

def audit(folder, frame_range=None):
 m=mujoco.MjModel.from_xml_path(str(folder/'scene.xml'));m.opt.disableflags=0;d=mujoco.MjData(m)
 q=np.load(folder/'g1_motion.npz')['qpos'];o=np.load(folder/'object_motion.npz');obj=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object');pelvis=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'pelvis')
 robot=[belongs(m,int(b),pelvis) for b in m.geom_bodyid];worst={};samples=[];vel=np.zeros(m.nv);vobj=np.zeros(3)
 native_max=0.;box_disagreements=[]
 object_geoms=np.flatnonzero(m.geom_bodyid==obj)
 scene_geoms=np.array([g for g in range(m.ngeom) if m.geom_bodyid[g]!=obj and not robot[g] and m.geom_contype[g]],dtype=int)
 first,last=(0,len(q)-1) if frame_range is None else sorted(frame_range)
 if not 0<=first<=last<len(q):raise ValueError('Invalid audit range')
 for f in range(first,last+1):
  for fraction in ([0,.25,.5,.75] if f<last else [0]):
   d.qpos[:]=q[f];d.mocap_pos[0]=o['position'][f];d.mocap_quat[0]=o['quaternion_wxyz'][f]
   if fraction:
    mujoco.mj_differentiatePos(m,vel,1.,q[f],q[f+1]);mujoco.mj_integratePos(m,d.qpos,vel,fraction)
    d.mocap_pos[0]=(1-fraction)*o['position'][f]+fraction*o['position'][f+1]
    # Shortest-arc quaternion interpolation, including object orientation.
    a=o['quaternion_wxyz'][f];b=o['quaternion_wxyz'][f+1];b=b if a@b>=0 else -b
    d.mocap_quat[0]=(1-fraction)*a+fraction*b;d.mocap_quat[0]/=np.linalg.norm(d.mocap_quat[0])
   kin(m,d);depth=0
   object_gap,object_pair=object_scene_distances(m,d,object_geoms,scene_geoms)
   if object_gap<0:
    depth=-object_gap
    key='DIRECT: '+' / '.join(mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or str(g) for g in object_pair)
    if -object_gap>worst.get(key,{}).get('depth_m',0):worst[key]=dict(depth_m=-object_gap,frame=f,fraction=fraction,bodies=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[g])) for g in object_pair])
   for c in stable_contacts(m,d):
    b1=int(m.geom_bodyid[c.geom1]);b2=int(m.geom_bodyid[c.geom2])
    if not(robot[c.geom1] or robot[c.geom2] or b1==obj or b2==obj):continue
    native=float(getattr(c,'native_distance',c.dist));native_max=max(native_max,-native)
    if native < -1e-8 and c.dist>=-1e-8:
     box_disagreements.append(dict(frame=f,fraction=fraction,geoms=[int(c.geom1),int(c.geom2)],native_depth_m=-native,sat_gap_m=float(c.dist)))
    depth=max(depth,-float(c.dist))
    if c.dist<0:
     key=' / '.join(mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,int(g)) or str(g) for g in [c.geom1,c.geom2])
     if -c.dist>worst.get(key,{}).get('depth_m',0):worst[key]=dict(depth_m=-float(c.dist),frame=f,fraction=fraction,bodies=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,b) for b in [b1,b2]])
   samples.append(dict(frame=f,fraction=fraction,depth_m=depth))
 q=q[first:last+1];o={k:v[first:last+1] for k,v in o.items() if getattr(v,'ndim',0)>0 and len(v)>last}
 body_columns=[m.jnt_qposadr[j] for j in range(1,m.njnt) if '_hand_' not in mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j)]
 result=dict(samples=len(samples),sampling_hz=120,max_penetration_m=max(x['depth_m'] for x in samples),samples_over_01mm=sum(x['depth_m']>.0001 for x in samples),samples_over_1mm=sum(x['depth_m']>.001 for x in samples),max_joint_step_deg=float(np.rad2deg(abs(np.diff(q[:,7:],axis=0))).max(initial=0.)),max_body_joint_step_deg=float(np.rad2deg(abs(np.diff(q[:,body_columns],axis=0))).max(initial=0.)),max_object_step_m=float(np.linalg.norm(np.diff(o['position'],axis=0),axis=1).max(initial=0.)),worst_pairs=dict(sorted(worst.items(),key=lambda x:-x[1]['depth_m'])[:20]),scope='Robot self, robot/environment, robot/object, object/environment using existing collision geometry; 120Hz interpolation, not continuous-time certification. Human mesh and force closure not certified.')
 result['max_joint_limit_violation_rad']=max([float(np.maximum(m.jnt_range[j,0]-q[:,m.jnt_qposadr[j]],0).max()) for j in range(1,m.njnt) if m.jnt_limited[j]]+[float(np.maximum(q[:,m.jnt_qposadr[j]]-m.jnt_range[j,1],0).max()) for j in range(1,m.njnt) if m.jnt_limited[j]],default=0.)
 result['finite']=bool(np.isfinite(q).all() and np.isfinite(o['position']).all())
 result['box_contact_method']='Exact 15-axis oriented-box separating inequalities; unchanged geometry and collision filters'
 result['native_contact_max_penetration_m']=native_max
 result['native_box_false_penetration_reports']=box_disagreements
 result['frame_range']=[first,last]
 result['full_sequence']=frame_range is None
 result['geometry_pass']=result['max_penetration_m']<=1e-8 and result['max_joint_limit_violation_rad']<=1e-6 and result['finite']
 write(folder/'dense_collision_audit.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--frame-range',type=int,nargs=2);a=p.parse_args();audit(a.folder,a.frame_range)

