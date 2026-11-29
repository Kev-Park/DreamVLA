"""Refine SMPL-X parameters with explicit human capsule/scene collision constraints.
The capsules are a documented approximation, not an exact skin-intersection test.
"""
import argparse,json,os,sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
ROOT=Path.home()/'kevin'
# Endpoints in SMPL24, anatomical radii in human metres.
PARTS=[('torso',0,12,.15),('head',15,15,.095),('left_upper_arm',16,18,.055),('left_forearm',18,20,.045),('right_upper_arm',17,19,.055),('right_forearm',19,21,.045),('left_thigh',1,4,.085),('left_shin',4,7,.055),('left_foot',7,10,.035),('right_thigh',2,5,.085),('right_shin',5,8,.055),('right_foot',8,11,.035)]
ADJACENT={(0,1),(0,2),(0,4),(0,6),(0,9),(2,3),(4,5),(6,7),(7,8),(9,10),(10,11)}

def proxy_model(folder,scale):
 tree=ET.parse(folder/'scene.xml');root=tree.getroot();world=root.find('worldbody')
 for child in list(world):
  if child.tag=='body' and child.get('name')=='pelvis':world.remove(child)
 for tag in ['actuator','sensor','contact','equality','keyframe']:
  for child in root.findall(tag):root.remove(child)
 pairs=ET.SubElement(root,'contact')
 for i,(name,a,b,radius) in enumerate(PARTS):
  body=ET.SubElement(world,'body',name='human_'+name,mocap='true')
  ET.SubElement(body,'geom',name='human_'+name,type='capsule',size=f'{radius*scale} .15',group='3',rgba='.4 .8 .4 .4')
 model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
 human=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'human_'+x[0]) for x in PARTS]
 fixed=[g for g in range(model.ngeom) if g not in human and model.geom_contype[g]]
 for i,g in enumerate(human):
  for other in fixed+[human[j] for j in range(i+1,len(human)) if (i,j) not in ADJACENT]:
   ET.SubElement(pairs,'pair',geom1=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,g),geom2=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,other))
 tree.write(folder/'human_collision_model.xml',encoding='unicode')
 return mujoco.MjModel.from_xml_path(str(folder/'human_collision_model.xml')),human

def main():
 p=argparse.ArgumentParser();p.add_argument('--clip',type=int,required=True);p.add_argument('--audit-only',action='store_true');a=p.parse_args()
 folder=ROOT/f'eval_videos/demo_reconstruction_v4/clip{a.clip:02d}';meta=json.loads((folder/'retarget_receipt.json').read_text());scale=meta['human_to_robot_scale']
 old=dict(np.load(folder/'human_parameters.npz'));objects=np.load(folder/'object_motion.npz')
 os.chdir(ROOT/'GVHMR');sys.path.insert(0,str(ROOT/'GVHMR'))
 import torch
 from hmr4d.utils.body_model.smplx_lite import SmplxLiteSmplN24
 torch.set_num_threads(2);torch.manual_seed(42);device='cuda'
 model24=SmplxLiteSmplN24().to(device).eval()
 params={k:torch.tensor(old['incam_'+k],device=device) for k in ['body_pose','betas','global_orient','transl']}
 initial={k:v.clone() for k,v in params.items()}
 if not a.audit_only and (folder/'human_collision_progress.npz').exists() and not (folder/'human_parameters_before_collision.npz').exists():
  progress=np.load(folder/'human_collision_progress.npz')
  params={k:torch.tensor(progress[k],device=device) for k in params}
 for k in ['body_pose','global_orient','transl']:params[k].requires_grad_(True)
 rotation=torch.tensor(meta['camera_to_robotworld_rotation'],device=device,dtype=torch.float32);position=torch.tensor(meta['camera_position'],device=device,dtype=torch.float32)
 model,human=proxy_model(folder,scale);data=mujoco.MjData(model);lookup={g:i for i,g in enumerate(human)}
 model.opt.disableflags &= ~(int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)|int(mujoco.mjtDisableBit.mjDSBL_CONTACT))
 mids=[model.body_mocapid[model.geom_bodyid[g]] for g in human]
 object_mid=model.body_mocapid[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'demo_object')]
 table_geom=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'table_top');sides={}
 common_table_side=None
 if a.clip in [3,4]:
  # These are floor-bottle reaches outside the table. Independent per-limb
  # above/below choices can demand contradictory positions of a shared elbow.
  mujoco.mj_kinematics(model,data)
  with torch.no_grad():reference_world=(model24(**initial)@rotation.T*scale+position).cpu().numpy()
  center=data.geom_xpos[table_geom];basis=data.geom_xmat[table_geom].reshape(3,3);size=model.geom_size[table_geom];choices=[]
  for axis in [0,1]:
   for sign in [-1,1]:
    normal=basis[:,axis]*sign
    if np.dot(np.array(meta['camera_position'])-center,normal)<=0:continue
    bound=np.dot(center,normal)+size[axis]
    needed=max(bound+radius*scale-np.min(reference_world[:,[u,v]]@normal) for _,u,v,radius in PARTS)
    choices.append((needed,axis,sign))
  _,axis,sign=min(choices);common_table_side=(axis,sign)
 def get_contacts(joints,frame,resolve=False):
  for index,(_,u,v,radius) in enumerate(PARTS):
   start,end=joints[u],joints[v];direction=end-start;length=np.linalg.norm(direction)
   axis=np.cross([0.,0.,1.],direction/max(length,1e-8));cos=direction[2]/max(length,1e-8)
   if np.linalg.norm(axis)<1e-8:quat=np.array([1.,0.,0.,0.]) if cos>0 else np.array([0.,1.,0.,0.])
   else:quat=Rotation.from_rotvec(axis/np.linalg.norm(axis)*np.arccos(np.clip(cos,-1,1))).as_quat()[[3,0,1,2]]
   data.mocap_pos[mids[index]]=(start+end)/2;data.mocap_quat[mids[index]]=quat
   model.geom_size[human[index],1]=length/2;model.geom_rbound[human[index]]=length/2+radius*scale
  lo=int(frame);hi=min(lo+1,len(objects['position'])-1);fraction=frame-lo
  data.mocap_pos[object_mid]=(1-fraction)*objects['position'][lo]+fraction*objects['position'][hi];data.mocap_quat[object_mid]=objects['quaternion_wxyz'][lo]
  mujoco.mj_kinematics(model,data);mujoco.mj_collision(model,data)
  rows=[];depths=[];names=[];handled=set()
  for c in data.contact:
   if c.dist>=-.0001:continue
   # The proximal thigh capsule caps both occupy the shared pelvis envelope.
   # Exempt only that joint region, not distal thigh/thigh crossings.
   if c.geom1 in lookup and c.geom2 in lookup and {lookup[c.geom1],lookup[c.geom2]}=={6,9}:
    fractions=[]
    for part in [6,9]:
     _,u,v,_=PARTS[part];axis=joints[v]-joints[u]
     fractions.append(np.dot(c.pos-joints[u],axis)/max(np.dot(axis,axis),1e-9))
    if max(fractions)<.15:continue
   if resolve and table_geom in [c.geom1,c.geom2]:
    human_geom=c.geom2 if c.geom1==table_geom else c.geom1
    if human_geom in lookup:
     if human_geom in handled:continue
     handled.add(human_geom);part=lookup[human_geom];_,u,v,radius=PARTS[part]
     center=data.geom_xpos[table_geom];basis=data.geom_xmat[table_geom].reshape(3,3);size=model.geom_size[table_geom]
     key=(frame,part)
     if common_table_side is not None:sides[key]=common_table_side
     if key not in sides:
      options=[]
      for axis in range(3):
       for sign in [-1,1]:
        normal=basis[:,axis]*sign;bound=np.dot(center,normal)+size[axis]+radius*scale
        options.append((bound-min(np.dot(joints[u],normal),np.dot(joints[v],normal)),axis,sign))
      _,axis,sign=min(options);sides[key]=(axis,sign)
     axis,sign=sides[key];normal=basis[:,axis]*sign;bound=np.dot(center,normal)+size[axis]+radius*scale
     for joint in [u,v]:
      depth=bound-np.dot(joints[joint],normal)
      if depth>0:
       weight=np.zeros((24,3));weight[joint]=normal;rows.append(weight);depths.append(float(depth));names.append(['human_'+PARTS[part][0],'table_top_halfspace'])
     continue
   weights=np.zeros((24,3));normal=np.array(c.frame[:3])
   for geom,sign in [(c.geom1,-1),(c.geom2,1)]:
    if geom not in lookup:continue
    _,u,v,_=PARTS[lookup[geom]];delta=joints[v]-joints[u]
    t=np.clip(np.dot(c.pos-joints[u],delta)/max(np.dot(delta,delta),1e-9),0,1)
    weights[u]+=sign*(1-t)*normal;weights[v]+=sign*t*normal
   rows.append(weights);depths.append(float(-c.dist));names.append([mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,int(g)) for g in [c.geom1,c.geom2]])
  return rows,depths,names
 optimizer=torch.optim.Adam([v for v in params.values() if v.requires_grad],lr=.004)
 first_max=0.;history=[]
 for iteration in range(0 if a.audit_only else 600):
  optimizer.zero_grad();incam=model24(**params);joints=incam@rotation.T*scale+position
  detached=joints.detach().cpu().numpy();frames=[];rows=[];depths=[];worst_pair=None;worst_depth=0
  for frame in range(len(detached)):
   rr,dd,nn=get_contacts(detached[frame],frame,resolve=True);rows+=rr;depths+=dd;frames += [frame]*len(rr)
   if dd and max(dd)>worst_depth:worst_depth=max(dd);worst_pair=[frame,nn[int(np.argmax(dd))]]
  middles={}
  if iteration%10==0 or not rows:
   for fraction in [.25,.5,.75]:
    middle=model24(**{k:(1-fraction)*v[:-1]+fraction*v[1:] for k,v in params.items()})
    middles[fraction]=middle@rotation.T*scale+position
   for frame in range(len(detached)-1):
    for fraction in [.25,.5,.75]:
     rr,dd,_=get_contacts(middles[fraction][frame].detach().cpu().numpy(),frame+fraction,resolve=True)
     rows+=rr;depths+=dd;frames += [frame+fraction]*len(rr)
  worst=max(depths,default=0.)
  if iteration==0:first_max=max([depth for frame in range(len(detached)) for depth in get_contacts(detached[frame],frame)[1]],default=0.)
  if iteration%20==0:
   print('HUMAN',iteration,'contacts',len(rows),'worst_mm',worst*1000,'pair',worst_pair,flush=True);history.append([iteration,len(rows),worst])
   np.savez(folder/'human_collision_progress.npz',**{k:v.detach().cpu().numpy() for k,v in params.items()})
  if not rows:break
  # Process a bounded set of independent frame constraints with exact pose
  # derivatives. This avoids a large momentum step distorting cleared frames.
  if len(rows)>128:
   per_frame={}
   for index,(frame,depth) in enumerate(zip(frames,depths)):
    key=int(frame)
    if key not in per_frame or depth>depths[per_frame[key]]:per_frame[key]=index
   chosen=sorted(per_frame.values(),key=lambda index:(-depths[index],frames[index]))[:128]
   rows=[rows[i] for i in chosen];depths=[depths[i] for i in chosen];frames=[frames[i] for i in chosen]
  w=torch.tensor(np.array(rows),device=device,dtype=torch.float32);ids=torch.tensor(np.floor(frames),device=device,dtype=torch.long);fraction=torch.tensor(np.array(frames)-np.floor(frames),device=device,dtype=torch.float32)[:,None,None]
  sampled=torch.stack([joints[int(frame)] if frame==int(frame) else middles[frame-int(frame)][int(frame)] for frame in frames])
  change=((sampled-sampled.detach())*w).sum((1,2));required=torch.tensor(depths,device=device,dtype=torch.float32)+.001
  if len(rows)<=200:
   # Resolve the sparse final contacts with the actual SMPL parameter Jacobian,
   # rather than momentum steps which can oscillate across thin obstacles.
   variables=[params[k] for k in ['body_pose','global_orient','transl']]
   values=(sampled*w).sum((1,2));jac=[]
   for value in values:
    gradients=torch.autograd.grad(value,variables,retain_graph=True)
    jac.append(torch.cat([g.reshape(-1) for g in gradients]))
   J=torch.stack(jac)
   if not torch.isfinite(J).all():raise RuntimeError('Nonfinite SMPL collision Jacobian; refusing an invalid correction')
   # Normalize rows before the damped solve: large pose derivatives can erase
   # fixed float32 damping and make the Gram matrix numerically singular.
   J64=J.double();row_scale=J64.norm(dim=1).clamp(min=1.)
   normalized=J64/row_scale[:,None]
   delta=(normalized.T@torch.linalg.solve(normalized@normalized.T+torch.eye(len(rows),device=device,dtype=torch.float64)*.001,required.double()/row_scale)).to(J.dtype)
   with torch.no_grad():
    # Uniform trust-region scaling preserves the computed correction direction;
    # clipping individual pose coordinates can reverse its geometric effect.
    originals=[v.clone() for v in variables];factor=min(.8,.025/max(float(delta.abs().max()),1e-9))
    reference_values=(sampled.detach()*w).sum((1,2));before=float(required.square().sum());accepted=False
    for trial in range(8):
     offset=0
     for variable,old_value in zip(variables,originals):
      size=variable.numel();variable.copy_(old_value+delta[offset:offset+size].reshape_as(variable)*factor);offset+=size
     frac=fraction[:,0,:]
     candidate_params={k:(1-frac)*v[ids]+frac*v[(ids+1).clamp(max=len(joints)-1)] for k,v in params.items()}
     candidate=model24(**candidate_params)@rotation.T*scale+position
     movement=(candidate*w).sum((1,2))-reference_values
     after=float((required-movement).square().sum())
     if after<before:
      accepted=True;break
     factor*=.5
    if not accepted:
     for variable,old_value in zip(variables,originals):variable.copy_(old_value)
    if iteration%20==0:print('PROJECTION',iteration,'accepted',accepted,'scale',factor,'residual_ratio',after/max(before,1e-12),flush=True)
   continue
  collision=(required-change).square().mean()*1000
  prior=1e-4*(params['body_pose']-initial['body_pose']).square().mean()+1e-3*(params['transl']-initial['transl']).square().mean()
  smooth=(joints[2:]-2*joints[1:-1]+joints[:-2]).square().mean()*.01
  # This is a projection from an already fitted trajectory. Pulling cleared
  # frames back toward the penetrating reference creates a limit cycle.
  loss=collision;loss.backward()
  active=torch.zeros(len(joints),device=device,dtype=torch.bool);active[ids]=True;active[(ids[fraction[:,0,0]>0]+1).clamp(max=len(joints)-1)]=True
  previous={k:v.detach().clone() for k,v in params.items() if v.requires_grad}
  for value in params.values():
   if not value.requires_grad:continue
   value.grad[~active]=0
   for state_key in ['exp_avg','exp_avg_sq']:
    if state_key in optimizer.state[value]:optimizer.state[value][state_key][~active]=0
  optimizer.step()
  with torch.no_grad():
   maximum=torch.zeros(len(joints),device=device)
   for index,depth in zip(frames,depths):
    lo=int(index);hi=min(lo+1,len(joints)-1) if index>lo else lo;maximum[lo]=torch.maximum(maximum[lo],maximum.new_tensor(depth));maximum[hi]=torch.maximum(maximum[hi],maximum.new_tensor(depth))
   for key,old_value in previous.items():
    bound=(maximum/scale*(.25 if key=='transl' else .5)).clamp(min=1e-5)[:,None]
    params[key].copy_(old_value+(params[key]-old_value).clamp(min=-bound,max=bound))
  if iteration in [200,400]:
   for group in optimizer.param_groups:group['lr']*=.5
 with torch.no_grad():
  incam=model24(**params).cpu().numpy();skeleton_root=model24.get_skeleton(params['betas'])[:,0].cpu().numpy()
 # Retain the original fixed camera transform for exported global parameters.
 c=old['incam_joints_smpl24'][0];w=old['global_joints_smpl24'][0];u,_,vt=np.linalg.svd((c-c.mean(0)).T@(w-w.mean(0)));R=vt.T@u.T
 if np.linalg.det(R)<0:vt[-1]*=-1;R=vt.T@u.T
 t=w.mean(0)-R@c.mean(0)
 export=dict(fps=old['fps'],K_fullimg=old['K_fullimg'],incam_joints_smpl24=incam)
 for k,v in params.items():export['incam_'+k]=v.detach().cpu().numpy()
 export['global_body_pose']=export['incam_body_pose'].copy();export['global_betas']=export['incam_betas'].copy()
 export['global_global_orient']=Rotation.from_matrix(R@Rotation.from_rotvec(export['incam_global_orient']).as_matrix()).as_rotvec().astype(np.float32)
 export['global_transl']=((export['incam_transl']+skeleton_root)@R.T+t-skeleton_root).astype(np.float32)
 with torch.no_grad():export['global_joints_smpl24']=model24(**{k:torch.tensor(export['global_'+k],device=device) for k in params}).cpu().numpy()
 if not (folder/'human_parameters_before_collision.npz').exists():np.savez(folder/'human_parameters_before_collision.npz',**old)
 np.savez(folder/'human_parameters.npz',**export)
 world=incam@np.array(meta['camera_to_robotworld_rotation']).T*scale+np.array(meta['camera_position']);issues=[]
 for frame in range(len(world)):
  _,depths,names=get_contacts(world[frame],frame)
  if depths:issues.append(dict(frame=frame,depths_m=depths,pairs=names))
 interpolated=[]
 with torch.no_grad():
  for fraction in [.25,.5,.75]:
   middle=model24(**{k:(1-fraction)*v[:-1]+fraction*v[1:] for k,v in params.items()}).cpu().numpy()
   middle=middle@np.array(meta['camera_to_robotworld_rotation']).T*scale+np.array(meta['camera_position'])
   for frame in range(len(middle)):
    _,depths,names=get_contacts(middle[frame],frame+fraction)
    if depths:interpolated.append(dict(frame=frame+fraction,depths_m=depths,pairs=names))
 motion=dict(np.load(folder/'g1_motion.npz'));motion['target_joints_zup']=world;np.savez(folder/'g1_motion.npz',**motion)
 report=dict(complete=True,collision_detection_enabled=True,passed=not issues and not interpolated,frames=len(world),max_penetration_before_m=first_max,max_penetration_after_m=max([d for x in issues+interpolated for d in x['depths_m']],default=0),frames_with_penetration=len(issues),interpolated_samples_with_penetration=len(interpolated),history=history,contacts=issues,interpolated_contacts=interpolated,collision_parts=PARTS,structural_adjacency_exclusions=sorted(ADJACENT),pelvis_envelope_exclusion='Thigh/thigh contacts within proximal 15 percent of both thigh capsule axes only',scope='SMPL-X pose and translation optimized against anatomical capsule proxies and inferred scene/object geometry. Stored poses and 3 parameter-interpolated samples per interval tested. Human skin triangle intersections and continuous-time clearance not certified.',max_joint_correction_m=float(np.linalg.norm(incam-np.load(folder/'human_parameters_before_collision.npz')['incam_joints_smpl24'],axis=-1).max()),review_required=True)
 (folder/'human_collision_audit.json').write_text(json.dumps(report,indent=2));print('HUMAN_AUDIT',{k:v for k,v in report.items() if k not in ['contacts','interpolated_contacts','history']},flush=True)
if __name__=='__main__':main()
