"""Refit parametric human skin against scene solids with dense image-pose priors.

Optimizes SMPL-X body, translation and hand articulation; scene and robot motion
are unchanged. Outputs remain candidates until independent mesh and visual audit.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from fit_demo_dreamcontrol_hands import belongs, write


def run(source,destination):
    destination.mkdir(parents=True,exist_ok=False)
    for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json','dense_collision_audit.json']:
        if (source/name).exists():shutil.copy2(source/name,destination/name)
    (destination/'environment').symlink_to((source/'environment').resolve(),target_is_directory=True)
    shutil.copy2(source.parent/'shared_scene.json',destination.parent/'shared_scene.json')
    shutil.copy2(__file__,destination/'human_repair_source.py')
    torch.set_num_threads(1)
    root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
    from hmr4d.utils.body_model.smplx_lite import SmplxLite,SmplxLiteSmplN24
    device='cuda';model=SmplxLite().to(device).eval();jmodel=SmplxLiteSmplN24().to(device).eval()
    old=dict(np.load(source/'human_parameters.npz'));meta=json.loads((source/'retarget_receipt.json').read_text());objects=np.load(source/'object_motion.npz')
    n=len(old['incam_body_pose']);tensor=lambda x:torch.tensor(np.array(x),dtype=torch.float32,device=device)
    prior={k:tensor(old['incam_'+k]) for k in ['body_pose','betas','global_orient','transl']}
    pose=prior['body_pose'].clone().requires_grad_();translation=prior['transl'].clone().requires_grad_()
    other_prior=model.other_default_pose.detach().expand(n,-1).clone();other=other_prior.clone().requires_grad_()
    R=tensor(meta['camera_to_robotworld_rotation']);C=tensor(meta['camera_position']);scale=meta['human_to_robot_scale'];K=tensor(old['K_fullimg'])
    reference_archive=np.load(source.parents[1]/'demo_reconstruction_v12_review2'/source.name/'human_parameters.npz')
    reference_joints=tensor(reference_archive['incam_joints_smpl24']);reference_pixels=torch.einsum('fvc,fdc->fvd',reference_joints,K);reference_pixels=reference_pixels[...,:2]/reference_pixels[...,2:]
    m=mujoco.MjModel.from_xml_path(str(source/'scene.xml'));d=mujoco.MjData(m);pelvis=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'pelvis')
    supported={int(x) for x in [mujoco.mjtGeom.mjGEOM_BOX,mujoco.mjtGeom.mjGEOM_CYLINDER,mujoco.mjtGeom.mjGEOM_CAPSULE,mujoco.mjtGeom.mjGEOM_SPHERE]}
    with torch.no_grad():world=model(**prior)@R.T*scale+C;lo=world.amin((0,1)).cpu().numpy()-.15;hi=world.amax((0,1)).cpu().numpy()+.15
    d.mocap_pos[0]=objects['position'][0];d.mocap_quat[0]=objects['quaternion_wxyz'][0];mujoco.mj_kinematics(m,d)
    geoms=[];floor_height=-np.inf
    for g in range(m.ngeom):
        name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or ''
        if name in ['collision_floor','v6_floor_slab']:
            floor_height=max(floor_height,d.geom_xpos[g,2]+np.abs(d.geom_xmat[g].reshape(3,3)[2])@m.geom_size[g]);continue
        if not m.geom_contype[g] or belongs(m,int(m.geom_bodyid[g]),pelvis) or m.geom_type[g] not in supported:continue
        radius=float(m.geom_rbound[g])
        dynamic=m.body_mocapid[m.geom_bodyid[g]]>=0
        if dynamic or np.all(d.geom_xpos[g]+radius>=lo) and np.all(d.geom_xpos[g]-radius<=hi):geoms.append(g)
    centers=[];rotations=[]
    for f in range(n):
        d.mocap_pos[0]=objects['position'][f];d.mocap_quat[0]=objects['quaternion_wxyz'][f];mujoco.mj_kinematics(m,d);centers.append(d.geom_xpos[geoms].copy());rotations.append(d.geom_xmat[geoms].reshape(-1,3,3).copy())
    centers=tensor(centers);rotations=tensor(rotations);sizes=tensor(m.geom_size[geoms]);types=m.geom_type[geoms]
    table=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'table_top');table_R=d.geom_xmat[table].reshape(3,3);table_center=d.geom_xpos[table].copy()
    edge_axis=1;edge_sign=-1.
    if source.name in ['clip05','clip06']:
        local_object=(objects['position'][0]-table_center)@table_R
        edge_axis=int(np.argmin(m.geom_size[table,:2]-np.abs(local_object[:2])));edge_sign=float(np.sign(local_object[edge_axis]))
    normal=table_R[:,edge_axis]*edge_sign;bound=float(table_center@normal+m.geom_size[table,edge_axis]);normal=tensor(normal)
    tabletop=float(table_center[2]+m.geom_size[table,2])
    floor_reach=source.name in ['clip03','clip04','clip05','clip06']
    optimizer=torch.optim.Adam([pose,translation,other],lr=.003)
    labels=model.lbs_weights.argmax(1)
    foot_groups=[torch.where((labels==a)|(labels==b))[0] for a,b in [(7,10),(8,11)]]
    digit_groups=[torch.where(labels==j)[0] for j in ([42,45,54] if source.name not in ['clip05','clip06'] else [27,30,39,42,45,54])]
    reference_world=reference_joints@R.T*scale+C
    contact_gate=torch.exp(-((reference_world[:,21]-tensor(objects['position'])).norm(dim=-1)/.14).pow(4))
    if source.name in ['clip05','clip06']:
        height=json.loads((source/'scene_parameters.json').read_text())['object']['height']
        lift=(tensor(objects['position'][:,2])-height/2-float(floor_height)).clamp_min(0)
        contact_gate=torch.maximum(torch.exp(-((reference_world[:,[20,21]].mean(1)-tensor(objects['position'])).norm(dim=-1)/.30).pow(4)),torch.tanh(lift/.002))
    object_indices=[i for i,g in enumerate(geoms) if m.body_mocapid[m.geom_bodyid[g]]>=0]
    faces=torch.tensor(np.asarray(model.faces.detach().cpu() if torch.is_tensor(model.faces) else model.faces,dtype=np.int64),device=device)
    torso_labels=torch.tensor([0,1,2,3,4,5,6,9,12,13,14],device=device)
    torso_faces=faces[torch.isin(labels[faces],torso_labels).all(1)][::3]
    arm_vertices=torch.where(torch.isin(labels,torch.tensor([16,17,18,19,20,21]+list(range(25,55)),device=device)))[0][::4]
    pose_radius=torch.full_like(pose,.5)
    for joint in [7,8,10,11]:pose_radius[:,(joint-1)*3:joint*3]=.9
    crate_clip=source.name in ['clip05','clip06']
    if crate_clip:
        for joint in [16,17,18,19,20,21]:pose_radius[:,(joint-1)*3:joint*3]=1.2
        for joint in [20,21]:pose_radius[:,(joint-1)*3:joint*3]=np.pi
        dimensions=np.array(json.loads((source/'scene_parameters.json').read_text())['object']['dimensions'])
        object_R=Rotation.from_quat(objects['quaternion_wxyz'][:,[1,2,3,0]]).as_matrix()
        wrist_targets=tensor(np.stack([objects['position']+np.einsum('fij,j->fi',object_R,np.array([side*(dimensions[0]/2+.035),0,dimensions[2]/2+.075])) for side in [1,-1]],axis=1))
        settings=json.loads((source/'manual_path_edits.json').read_text())
        if settings.get('grasp_layout')=='front_rim':
            wrist_targets=tensor(np.stack([objects['position']+np.einsum('fij,j->fi',object_R,np.array([side*.07,dimensions[1]/2+.035,dimensions[2]/2+.075])) for side in [1,-1]],axis=1))
        front_rail_index=max([i for i in object_indices if m.geom_type[geoms[i]]==mujoco.mjtGeom.mjGEOM_BOX and m.geom_size[geoms[i],0]>.1 and m.geom_pos[geoms[i],1]>0],key=lambda i:m.geom_pos[geoms[i],2])
    with torch.no_grad():
        neutral_params=dict(body_pose=torch.zeros_like(pose[:1]),betas=prior['betas'][:1],global_orient=torch.zeros_like(prior['global_orient'][:1]),transl=torch.zeros_like(translation[:1]))
        saved_other=model.other_default_pose;model.other_default_pose=other_prior[:1]
        neutral_skin=model(**neutral_params)[0];neutral_joints=jmodel(**neutral_params)[0];model.other_default_pose=saved_other
    foot_joint_targets=reference_world[:,[7,10,8,11]].clone()
    for group,indices in zip(foot_groups,[(0,1),(2,3)]):
        neutral_bottom=neutral_skin[group,1].min()
        for index in indices:foot_joint_targets[:,index,2]=float(floor_height)+.002+(neutral_joints[[7,10,8,11][index],1]-neutral_bottom)*scale
    original_pose=tensor(reference_archive['incam_body_pose']);original_translation=tensor(reference_archive['incam_transl'])
    body_weights=torch.full_like(pose,20.);body_weights[:,45:]=.3
    history=[]
    for iteration in range(1000):
        optimizer.param_groups[0]['lr']=.003 if iteration<500 else .001 if iteration<850 else .0002
        optimizer.zero_grad();model.other_default_pose=other
        params=dict(body_pose=pose,betas=prior['betas'],global_orient=prior['global_orient'],transl=translation)
        vertices=model(**params);world=vertices@R.T*scale+C
        distances=[world[...,2]-float(floor_height)]
        for index,kind in enumerate(types):
            v=torch.einsum('fvc,fcd->fvd',world-centers[:,index,None,:],rotations[:,index]);size=sizes[index]
            if kind==mujoco.mjtGeom.mjGEOM_BOX:
                z=v.abs()-size;dist=z.clamp_min(0).norm(dim=-1)+z.amax(-1).clamp_max(0)
            elif kind==mujoco.mjtGeom.mjGEOM_SPHERE:dist=v.norm(dim=-1)-size[0]
            elif kind==mujoco.mjtGeom.mjGEOM_CAPSULE:
                z=v[...,2]-v[...,2].clamp(-size[1],size[1]);dist=torch.cat([v[...,:2],z[...,None]],-1).norm(dim=-1)-size[0]
            else:
                z=torch.stack([v[...,:2].norm(dim=-1)-size[0],v[...,2].abs()-size[1]],-1);dist=z.clamp_min(0).norm(dim=-1)+z.amax(-1).clamp_max(0)
            distances.append(dist)
        if crate_clip:
            local_crate=torch.einsum('fvc,fcd->fvd',world-tensor(objects['position'])[:,None,:],tensor(object_R))
            box=local_crate.abs()-tensor(dimensions/2+np.array([.008,.008,0.]))
            envelope=box.clamp_min(0).norm(dim=-1)+box.amax(-1).clamp_max(0)
            # Fingers may enter the empty crate to curl around its real rim.
            # Actual rail/rib solids remain in the collision objective and audit.
            envelope=torch.where((labels>=25)[None,:],torch.ones_like(envelope),envelope)
            distances.append(envelope)
        minimum=torch.stack(distances).amin(0);penetration=(.001-minimum).clamp_min(0)
        collision=penetration.topk(256,dim=1).values.square().mean()+penetration.amax(1).square().mean()
        if floor_reach:
            # Route the body past the near edge consistently instead of letting
            # adjacent skin vertices escape through opposite faces of a thin slab.
            height_gate=torch.sigmoid((world[...,2]-(tabletop-.10))/.01)*torch.sigmoid(((tabletop+.015)-world[...,2])/.01)
            local=(world-tensor(table_center))@tensor(table_R)
            footprint=torch.sigmoid((m.geom_size[table,0]+.02-local[...,0].abs())/.01)*torch.sigmoid((m.geom_size[table,1]+.02-local[...,1].abs())/.01)
            lateral=(bound+.002-world@normal).clamp_min(0)*height_gate*footprint
            collision+=lateral.topk(128,dim=1).values.square().mean()
        # Signed nearest torso-surface separation for articulated arms/hands.
        # Nearest-face selection is discrete; gradients flow through selected skin.
        tf=world[:,torso_faces];tc=tf.mean(2);tn=torch.nn.functional.normalize(torch.cross(tf[:,:,1]-tf[:,:,0],tf[:,:,2]-tf[:,:,0],dim=-1),dim=-1)
        av=world[:,arm_vertices]
        with torch.no_grad():near=torch.cdist(av.detach(),tc.detach()).argmin(-1)
        closest=tc.gather(1,near[...,None].expand(-1,-1,3));normals=tn.gather(1,near[...,None].expand(-1,-1,3))
        offset=av-closest;signed=(offset*normals).sum(-1)
        self_depth=(.002-signed).clamp_min(0)*(offset.norm(dim=-1)<.07)
        self_collision=self_depth.topk(32,dim=1).values.square().mean()+self_depth.amax(1).square().mean()
        joints=jmodel(**params);pixels=torch.einsum('fvc,fdc->fvd',joints,K);pixels=pixels[...,:2]/pixels[...,2:]
        reprojection=((pixels-reference_pixels)/20).square().mean()
        regular=((pose-original_pose).square()*body_weights).mean()+(translation-original_translation).square().mean()*1000+(other-other_prior).square().mean()*10
        temporal=pose.new_tensor(0.)
        if n>1:
            temporal=((pose[1:]-pose[:-1])-(prior['body_pose'][1:]-prior['body_pose'][:-1])).square().mean()*2
            temporal+=((translation[1:]-translation[:-1])-(prior['transl'][1:]-prior['transl'][:-1])).square().mean()*100
        support=world.new_tensor(0.)
        if source.name in ['clip01','clip02','clip03','clip04','clip05','clip06']:
            for ids in foot_groups:
                sole=world[:,ids,2].amin(1)
                support+=(sole-float(floor_height)-.002).square().mean()*1e6
        foot_joints_world=joints[:,[7,10,8,11]]@R.T*scale+C
        support+=(foot_joints_world-foot_joint_targets).square().mean()*2e4
        contact_loss=world.new_tensor(0.)
        if crate_clip:
            contact_loss=((joints[:,[20,21]]@R.T*scale+C-wrist_targets).square().sum(-1)*contact_gate[:,None]).mean()*5000
            object_distance=distances[front_rail_index+1]
            for ids in digit_groups:
                nearest=(object_distance[:,ids]-.001).abs().topk(5,dim=1,largest=False).values.mean(1)
                contact_loss+=(nearest.square()*contact_gate).mean()*1e5
        elif object_indices:
            object_distance=torch.stack([distances[i+1] for i in object_indices]).amin(0)
            for ids in digit_groups:
                nearest=(object_distance[:,ids]-.001).abs().topk(5,dim=1,largest=False).values.mean(1)
                contact_loss+=(nearest.square()*contact_gate).mean()*5e3
        loss=collision*(1e5 if iteration<120 else 1e6)+self_collision*1e6+reprojection*10+regular+temporal+support+contact_loss
        loss.backward();torch.nn.utils.clip_grad_norm_([pose,translation,other],10);optimizer.step()
        with torch.no_grad():
            pose.copy_(torch.maximum(torch.minimum(pose,prior['body_pose']+pose_radius),prior['body_pose']-pose_radius))
            # Grasp repair must not invent a new gaze or large trunk bend.
            for joint in [12,15]:pose[:,(joint-1)*3:joint*3]=original_pose[:,(joint-1)*3:joint*3]
            for joint in [3,6,9]:
                sl=slice((joint-1)*3,joint*3)
                pose[:,sl]=torch.maximum(torch.minimum(pose[:,sl],original_pose[:,sl]+.15),original_pose[:,sl]-.15)
            translation.copy_(torch.maximum(torch.minimum(translation,prior['transl']+.15),prior['transl']-.15))
            other[:,:9]=other_prior[:,:9];other[:,9:]=torch.maximum(torch.minimum(other[:,9:],other_prior[:,9:]+.15),other_prior[:,9:]-.15)
        if iteration%20==0:
            row=dict(iteration=iteration,max_penetration_m=float((-minimum).clamp_min(0).max()),self_torso_depth_m=float(self_depth.max()),mean_joint_pixel_shift=float((pixels-reference_pixels).norm(dim=-1).mean()),loss=float(loss))
            if crate_clip:
                errors=(joints[:,[20,21]]@R.T*scale+C-wrist_targets).norm(dim=-1)
                selected=contact_gate>.9
                row['contact_wrist_errors_mean_m']=errors[selected].mean(0).detach().cpu().tolist() if selected.any() else None
                row['contact_wrist_errors_max_m']=errors[selected].amax(0).detach().cpu().tolist() if selected.any() else None
            history.append(row);print(json.dumps(row),flush=True)
    old['incam_body_pose']=pose.detach().cpu().numpy();old['incam_transl']=translation.detach().cpu().numpy();old['incam_other_pose']=other.detach().cpu().numpy()
    with torch.no_grad():old['incam_joints_smpl24']=jmodel(body_pose=pose,betas=prior['betas'],global_orient=prior['global_orient'],transl=translation).cpu().numpy()
    old['global_body_pose']=old['incam_body_pose'].copy();old['global_other_pose']=old['incam_other_pose'].copy()
    mapping=Rotation.from_rotvec(old['global_global_orient']).as_matrix()@np.swapaxes(Rotation.from_rotvec(old['incam_global_orient']).as_matrix(),1,2)
    old['global_transl']=old['global_transl']+np.einsum('fij,fj->fi',mapping,old['incam_transl']-prior['transl'].cpu().numpy())
    with torch.no_grad():old['global_joints_smpl24']=jmodel(**{k:tensor(old['global_'+k]) for k in ['body_pose','betas','global_orient','transl']}).cpu().numpy()
    np.savez(destination/'human_parameters.npz',**old)
    motion=dict(np.load(destination/'g1_motion.npz'));motion['target_joints_zup']=old['incam_joints_smpl24']@np.array(meta['camera_to_robotworld_rotation']).T*scale+np.array(meta['camera_position']);np.savez(destination/'g1_motion.npz',**motion)
    write(destination/'human_skin_fit.json',dict(history=history,scope='Skin vertices versus analytic scene solids; self-intersection and unsupported meshes still require audit',source=str(source),scene_modified=False,conservative_crate_envelope=crate_clip,robot_qpos_modified=False,review_required=True))
    print('HUMAN_SKIN_FIT_COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);a=p.parse_args();run(a.source.resolve(),a.destination.resolve())
