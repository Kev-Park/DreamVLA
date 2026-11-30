"""Stored-pose collision diagnostics on isolated copies of v6 scene models."""
import collections,json,shutil,tempfile
from pathlib import Path
import mujoco,numpy as np
from scipy.spatial.transform import Rotation
from refine_demo_scene_v4 import collision_model,contacts
from refine_demo_human_collisions import proxy_model,PARTS,ADJACENT

ROOT=Path.home()/'kevin/eval_videos/demo_reconstruction_v6'

def main():
 out=ROOT/'collision_review';out.mkdir(exist_ok=True)
 (out/'complete.json').write_text(json.dumps(dict(complete=False,clips=0)))
 for clip in range(1,7):
  folder=ROOT/f'clip{clip:02d}';motion=np.load(folder/'g1_motion.npz');obj=np.load(folder/'object_motion.npz');meta=json.loads((folder/'retarget_receipt.json').read_text());scale=meta['human_to_robot_scale']
  with tempfile.TemporaryDirectory(prefix='audit_model_',dir=out) as temporary:
   stage=Path(temporary);shutil.copy2(folder/'scene.xml',stage/'scene.xml');(stage/'environment').symlink_to(folder/'environment',target_is_directory=True)
   model=collision_model(stage);data=mujoco.MjData(model)
   counts=collections.Counter();maximum={};badframes=0
   for frame,q in enumerate(motion['qpos']):
    data.qpos[:]=q;data.mocap_pos[0]=obj['position'][frame];data.mocap_quat[0]=obj['quaternion_wxyz'][frame];found=contacts(model,data)
    if found:badframes+=1
    for c in found:
     key=' / '.join(sorted(mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,int(g)) or str(g) for g in [c.geom1,c.geom2]));counts[key]+=1;maximum[key]=max(maximum.get(key,0),float(-c.dist))
   robot=dict(frames_with_penetration=badframes,max_penetration_m=max(maximum.values(),default=0),pairs=[dict(pair=k,contact_samples=v,max_penetration_m=maximum[k]) for k,v in counts.most_common()])
   model,human=proxy_model(stage,scale);data=mujoco.MjData(model);lookup={g:i for i,g in enumerate(human)};mids=[model.body_mocapid[model.geom_bodyid[g]] for g in human]
   body=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'demo_object');omid=model.body_mocapid[body]
   h=np.load(folder/'human_parameters.npz');world=h['incam_joints_smpl24']@np.array(meta['camera_to_robotworld_rotation']).T*scale+np.array(meta['camera_position'])
   counts=collections.Counter();maximum={};badframes=0
   for frame,joints in enumerate(world):
    for i,(_,u,v,radius) in enumerate(PARTS):
     start,end=joints[u],joints[v];direction=end-start;length=np.linalg.norm(direction);axis=np.cross([0.,0.,1.],direction/max(length,1e-8));cos=direction[2]/max(length,1e-8)
     if np.linalg.norm(axis)<1e-8:quat=np.array([1.,0,0,0]) if cos>=0 else np.array([0.,1,0,0])
     else:quat=Rotation.from_rotvec(axis/np.linalg.norm(axis)*np.arccos(np.clip(cos,-1,1))).as_quat()[[3,0,1,2]]
     data.mocap_pos[mids[i]]=(start+end)/2;data.mocap_quat[mids[i]]=quat;model.geom_size[human[i],1]=length/2;model.geom_rbound[human[i]]=length/2+radius*scale
    data.mocap_pos[omid]=obj['position'][frame];data.mocap_quat[omid]=obj['quaternion_wxyz'][frame];bad=False
    for c in contacts(model,data):
     if c.geom1 not in lookup and c.geom2 not in lookup:continue
     if c.geom1 in lookup and c.geom2 in lookup and {lookup[c.geom1],lookup[c.geom2]}=={6,9}:
      fractions=[]
      for i in [6,9]:
       _,u,v,_=PARTS[i];axis=joints[v]-joints[u];fractions.append(np.dot(c.pos-joints[u],axis)/max(np.dot(axis,axis),1e-9))
      if max(fractions)<.15:continue
     bad=True;key=' / '.join(sorted(mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,int(g)) or str(g) for g in [c.geom1,c.geom2]));counts[key]+=1;maximum[key]=max(maximum.get(key,0),float(-c.dist))
    badframes+=int(bad)
   human_report=dict(frames_with_penetration=badframes,max_penetration_m=max(maximum.values(),default=0),pairs=[dict(pair=k,contact_samples=v,max_penetration_m=maximum[k]) for k,v in counts.most_common()])
  report=dict(clip=clip,frames=len(world),tolerance_m=.0001,collision_detection_enabled=True,robot_and_object=robot,human=human_report,passed=robot['frames_with_penetration']==0 and human_report['frames_with_penetration']==0,scope='Stored poses only; configured G1/scene geoms and 12 human capsule proxies. Adjacent anatomical parts and proximal thigh shared-pelvis envelope excluded. Original G1 knee/ankle convex-hull exclusions retained. No skin, dynamics or continuous-time guarantee.',motion_changed=False)
  (out/f'clip{clip:02d}.json').write_text(json.dumps(report,indent=2));print('AUDIT',clip,robot['frames_with_penetration'],human_report['frames_with_penetration'],flush=True)
 (out/'complete.json').write_text(json.dumps(dict(complete=True,clips=6)))
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT);args=parser.parse_args();ROOT=args.root;main()
