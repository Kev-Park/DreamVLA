"""Surface-local appearance and penetration-constrained kinematic candidates.
Previous revisions stay intact. Collision diagnostics are geometric, not dynamics.
"""
import argparse
import json
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from reconstruct_demo_environment import generate, text

ROOT=Path.home()/'kevin'

def materials(folder,regenerate=True):
    out=folder/'environment'; params=json.loads((out/'parameters.json').read_text())
    params['texture_mapping']='surface_local'
    params['status']='candidate; surface-local procedural appearance and inferred hidden geometry'
    params['appearance_provenance']='Surface-local UV atlases with rectified observed pixels where supported; procedural completion elsewhere. No view-dependent projection or edge clamping. Unseen detail is inferred.'
    for s in params['surfaces']:
        source=s.get('source_texture',s['texture']); image=cv2.imread(str(out/(source+'.png')))
        mask_path=out/(source+'_observed_mask.png')
        mask=cv2.imread(str(mask_path),0) if mask_path.exists() else None
        colors=image[mask>0] if mask is not None and np.any(mask) else image.reshape(-1,3)
        color=np.median(colors,axis=0)
        corners=np.array(s['corners']); width=np.linalg.norm(corners[1]-corners[0]); height=np.linalg.norm(corners[3]-corners[0])
        w=int(np.clip(width*256,64,1536)); h=int(np.clip(height*256,64,1536))
        yy,xx=np.mgrid[:h,:w]; u=xx/max(w-1,1); v=yy/max(h-1,1)
        if 'apron' in s['name']: color=np.array([35.,35.,35.])
        # Deterministic subtle material variation, not camera lighting or shadows.
        grain=1.2*np.sin(xx*1.731+yy*2.113)
        if source=='curtain': grain=.8*np.sin(u*32*np.pi)+grain*.2
        atlas=np.clip(color+grain[...,None],0,255).astype(np.uint8)
        if s['name']=='table_surface' or (source=='table' and 'apron' not in s['name']):
            # Standard table-tennis white perimeter and centre stripe, in metres.
            line=(u*width<.02)|((1-u)*width<.02)|(v*height<.02)|((1-v)*height<.02)|(np.abs(v-.5)*height<.0015)
            atlas[line]=235
        # Bake source evidence into an intrinsic atlas once. Geometry and UVs
        # subsequently remain independent of the viewing camera. Invalid or
        # unobserved texels use the completed material, never clamped edge pixels.
        coverage=np.zeros((h,w),np.uint8)
        if image.shape[:2]==(960,1220) and source!='table':
            camera=params['camera'];K=np.array(camera['K']);R=np.array(camera['R_camera_to_world']);C=np.array(camera['position'])
            # Image row zero corresponds to OBJ v=1.
            vv=1-v
            world=((1-u)*(1-vv))[...,None]*corners[0]+(u*(1-vv))[...,None]*corners[1]+(u*vv)[...,None]*corners[2]+((1-u)*vv)[...,None]*corners[3]
            camera_points=(world-C)@R;projected=camera_points@K.T
            xy=projected[...,:2]/np.maximum(projected[...,2:],1e-6)
            source_valid=np.ones((960,1220),np.uint8)*255 if mask is None else mask.copy()
            missing=cv2.imread(str(out/'inferred_texture_mask.png'),0)
            source_valid[missing>0]=0
            source_valid=cv2.erode(source_valid,np.ones((3,3),np.uint8))
            observed=cv2.remap(image,xy[...,0].astype(np.float32),xy[...,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            valid=cv2.remap(source_valid,xy[...,0].astype(np.float32),xy[...,1].astype(np.float32),cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
            valid[camera_points[...,2]<=.1]=0
            # Suppress grazing projections whose appearance is poorly constrained.
            normal=np.cross(corners[1]-corners[0],corners[3]-corners[0]);normal/=np.linalg.norm(normal)
            rays=C-world;cosine=np.abs(rays@normal)/np.maximum(np.linalg.norm(rays,axis=-1),1e-6);valid[cosine<.2]=0
            alpha=cv2.GaussianBlur(valid.astype(np.float32)/255,(0,0),1.5);alpha[valid==0]=0
            atlas=np.clip(atlas*(1-alpha[...,None])+observed*alpha[...,None],0,255).astype(np.uint8);coverage=valid
        s['source_texture']=source; s['texture']='uv_'+s['name']
        s['material_provenance']={'method':'surface-rectified observed evidence plus procedural completion','observed_color_bgr':color.tolist(),'surface_extent_m':[width,height],'observed_texel_fraction':float((coverage>0).mean()),'inferred_detail':True,'table_markings':'metric procedural approximation' if source=='table' else None}
        temporary=out/(s['texture']+'.tmp.png')
        cv2.imwrite(str(temporary),atlas,[cv2.IMWRITE_PNG_COMPRESSION,0]);temporary.replace(out/(s['texture']+'.png'))
        cv2.imwrite(str(out/(s['texture']+'_observed_mask.png')),coverage,[cv2.IMWRITE_PNG_COMPRESSION,0])
    (out/'parameters.json').write_text(json.dumps(params,indent=2))
    if regenerate:generate(folder,params)

def collision_model(folder):
    tree=ET.parse(folder/'scene.xml'); world=tree.getroot().find('worldbody')
    option=tree.getroot().find('option')
    if option is None:option=ET.SubElement(tree.getroot(),'option')
    flag=option.find('flag')
    if flag is None:flag=ET.SubElement(option,'flag')
    flag.set('constraint','disable')  # Kinematic replay; allow mocap/world contact queries without a dynamics solve.
    for geom in list(world):
        if geom.get('name','').startswith('collision_'):world.remove(geom)
    # Surface render meshes remain separate from thin, solid collision proxies.
    params=json.loads((folder/'environment/parameters.json').read_text())
    exclusions=tree.getroot().find('contact')
    if exclusions is None: exclusions=ET.SubElement(tree.getroot(),'contact')
    for entry in list(exclusions):
        if entry.tag=='pair' or (entry.tag=='exclude' and entry.get('body1') in ['left_knee_link','right_knee_link']):exclusions.remove(entry)
    for side in ['left','right']:
        ET.SubElement(exclusions,'exclude',body1=side+'_knee_link',body2=side+'_ankle_roll_link')
    for s in params['surfaces']:
        c=np.array(s['corners']); a=c[1]-c[0]; b=c[3]-c[0]
        x=a/np.linalg.norm(a); z=np.cross(x,b); z/=np.linalg.norm(z); y=np.cross(z,x)
        rot=np.stack([x,y,z],axis=1); quat=Rotation.from_matrix(rot).as_quat()[[3,0,1,2]]
        # Table already has a solid top; apron is decoration on this assembly.
        if s['texture'].startswith('uv_table') or s['name']=='table_appearance' or s['name'].startswith('table_apron_'): continue
        ET.SubElement(world,'geom',name='collision_'+s['name'],type='box',pos=text(c.mean(0)-z*.005),quat=text(quat),size=text([np.linalg.norm(a)/2,np.linalg.norm(b)/2,.005]),group='3',rgba='0 0 0 0')
    for geom in world.findall('geom'):
        if geom.get('name','').startswith('env_background_robot_'):
            geom.set('contype','1');geom.set('conaffinity','1')
    # MuJoCo normally filters fixed/mocap versus world contacts. Explicit pairs
    # ensure object-floor and object-table penetration is audited as well.
    for index,geom in enumerate(world.iter('geom')):
        if not geom.get('name'):geom.set('name',f'v4_geom_{index}')
    draft=mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding='unicode'))
    object_id=mujoco.mj_name2id(draft,mujoco.mjtObj.mjOBJ_BODY,'demo_object')
    pelvis_id=mujoco.mj_name2id(draft,mujoco.mjtObj.mjOBJ_BODY,'pelvis')
    def under(body,ancestor):
        while body:
            if body==ancestor:return True
            body=int(draft.body_parentid[body])
        return False
    moving=[g for g in range(draft.ngeom) if under(int(draft.geom_bodyid[g]),object_id)]
    fixed=[g for g in range(draft.ngeom) if not under(int(draft.geom_bodyid[g]),object_id) and not under(int(draft.geom_bodyid[g]),pelvis_id) and draft.geom_contype[g]]
    for a in moving:
        for b in fixed:
            ET.SubElement(exclusions,'pair',geom1=mujoco.mj_id2name(draft,mujoco.mjtObj.mjOBJ_GEOM,a),geom2=mujoco.mj_id2name(draft,mujoco.mjtObj.mjOBJ_GEOM,b))
    tree.write(folder/'scene.xml',encoding='unicode')
    model=mujoco.MjModel.from_xml_path(str(folder/'scene.xml'))
    return model

def contacts(model,data):
    model.opt.disableflags &= ~(int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)|int(mujoco.mjtDisableBit.mjDSBL_CONTACT))
    mujoco.mj_kinematics(model,data)
    mujoco.mj_comPos(model,data)
    mujoco.mj_collision(model,data)
    return [c for c in data.contact if c.dist < -.0001]

def describe(model,c):
    def name(g):
        return mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,g) or ('geom_'+str(g))
    return {'pair':[name(c.geom1),name(c.geom2)],'depth_m':float(-c.dist)}

def refine(folder,model):
    source=dict(np.load(folder/'g1_motion.npz')); objects=dict(np.load(folder/'object_motion.npz'))
    data=mujoco.MjData(model); initial=source['qpos'].copy(); output=initial.copy()
    object_initial=objects['position'].copy(); bodypos=[]; before=[]; after=[]
    obj=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'demo_object')
    limited=[j for j in range(model.njnt) if model.jnt_limited[j]]
    allissues=[]
    for frame,q in enumerate(initial):
        data.qpos[:]=q; data.mocap_pos[0]=objects['position'][frame]; data.mocap_quat[0]=objects['quaternion_wxyz'][frame]
        cs=contacts(model,data); before.append(max([-c.dist for c in cs],default=0))
        if frame:
            correction=np.zeros(model.nv)
            mujoco.mj_differentiatePos(model,correction,1,initial[frame-1],output[frame-1])
            mujoco.mj_integratePos(model,data.qpos,correction,.95)
            data.mocap_pos[0]+=.95*(objects['position'][frame-1]-object_initial[frame-1])
        # Sequential projections of contact inequalities with a bounded update.
        # Both robot and demonstrated object can move; fixed room stays fixed.
        for iteration in range(160):
            cs=contacts(model,data)
            if not cs: break
            rows=[]; rhs=[]
            for c in cs:
                j1=np.zeros((3,model.nv)); j2=j1.copy()
                b1=int(model.geom_bodyid[c.geom1]); b2=int(model.geom_bodyid[c.geom2])
                mujoco.mj_jac(model,data,j1,None,c.pos,b1); mujoco.mj_jac(model,data,j2,None,c.pos,b2)
                normal=np.array(c.frame[:3]); row=np.r_[normal@(j2-j1),normal*((b2==obj)-(b1==obj))]
                if np.linalg.norm(row)>1e-9: rows.append(row); rhs.append(.0005-c.dist)
            if not rows: break
            J=np.array(rows); r=np.array(rhs)
            delta=J.T@np.linalg.solve(J@J.T+np.eye(len(J))*.002,r)
            delta=np.clip(delta,-.025,.025)
            mujoco.mj_integratePos(model,data.qpos,delta[:model.nv],.8)
            data.mocap_pos[0]+=.8*delta[model.nv:]
            for j in limited:
                qi=model.jnt_qposadr[j];data.qpos[qi]=np.clip(data.qpos[qi],*model.jnt_range[j])
        cs=contacts(model,data); after.append(max([-c.dist for c in cs],default=0))
        if cs: allissues.append({'frame':frame,'contacts':[describe(model,c) for c in cs]})
        output[frame]=data.qpos; objects['position'][frame]=data.mocap_pos[0]; bodypos.append(data.xpos.copy())
        if frame%30==0: print('FRAME',frame,'before_mm',before[-1]*1000,'after_mm',after[-1]*1000,flush=True)
    # Project violations at interpolated samples onto both bracketing keyframes.
    # Checking frames alone misses a hand crossing through a thigh between them.
    velocity=np.zeros(model.nv)
    for sweep in range(20):
        count=0
        for frame in range(len(output)-1):
            for t in [0.,.25,.5,.75,1.]:
                mujoco.mj_differentiatePos(model,velocity,1,output[frame],output[frame+1])
                data.qpos[:]=output[frame];mujoco.mj_integratePos(model,data.qpos,velocity,t)
                data.mocap_pos[0]=(1-t)*objects['position'][frame]+t*objects['position'][frame+1]
                data.mocap_quat[0]=objects['quaternion_wxyz'][frame]
                cs=contacts(model,data)
                if not cs: continue
                count+=1
                rows=[];rhs=[]
                for c in cs:
                    j1=np.zeros((3,model.nv));j2=j1.copy()
                    b1=int(model.geom_bodyid[c.geom1]);b2=int(model.geom_bodyid[c.geom2]);normal=np.array(c.frame[:3])
                    mujoco.mj_jac(model,data,j1,None,c.pos,b1);mujoco.mj_jac(model,data,j2,None,c.pos,b2)
                    row=np.r_[normal@(j2-j1),normal*((b2==obj)-(b1==obj))]
                    if np.linalg.norm(row)>1e-9:rows.append(row);rhs.append(.001-c.dist)
                if not rows:continue
                J=np.array(rows);delta=J.T@np.linalg.solve(J@J.T+np.eye(len(J))*.002,np.array(rhs));delta=np.clip(delta,-.025,.025)
                denom=(1-t)**2+t*t
                for index,weight in [(frame,1-t),(frame+1,t)]:
                    mujoco.mj_integratePos(model,output[index],delta[:model.nv],weight/denom*.8)
                    objects['position'][index]+=delta[model.nv:]*weight/denom*.8
                    for j in limited:
                        qi=model.jnt_qposadr[j];output[index,qi]=np.clip(output[index,qi],*model.jnt_range[j])
        print('TEMPORAL_SWEEP',sweep,'violating_samples',count,flush=True)
        if count==0:break
    bodypos=[];after=[];allissues=[]
    for frame,q in enumerate(output):
        data.qpos[:]=q;data.mocap_pos[0]=objects['position'][frame];data.mocap_quat[0]=objects['quaternion_wxyz'][frame]
        cs=contacts(model,data);after.append(max([-c.dist for c in cs],default=0));bodypos.append(data.xpos.copy())
        if cs:allissues.append({'frame':frame,'contacts':[describe(model,c) for c in cs]})
    source.update(qpos=output,root_translation=output[:,:3],root_quaternion_wxyz=output[:,3:7],joint_positions=output[:,7:],body_positions=np.array(bodypos),body_names=np.array([mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,i) or 'world' for i in range(model.nbody)]))
    # Old IK residuals are no longer authoritative after constraint projection.
    for key in ['fit_errors_m','orientation_errors_radians']: source.pop(key,None)
    np.savez(folder/'g1_motion.npz',**source);np.savez(folder/'object_motion.npz',**objects)
    # Audit between stored frames too, using quaternion-aware interpolation.
    interpolated=[]; velocity=np.zeros(model.nv)
    for frame in range(len(output)-1):
        mujoco.mj_differentiatePos(model,velocity,1,output[frame],output[frame+1])
        for t in [.25,.5,.75]:
            data.qpos[:]=output[frame];mujoco.mj_integratePos(model,data.qpos,velocity,t)
            data.mocap_pos[0]=(1-t)*objects['position'][frame]+t*objects['position'][frame+1]
            data.mocap_quat[0]=objects['quaternion_wxyz'][frame]
            cs=contacts(model,data)
            if cs: interpolated.append({'frame':frame+t,'contacts':[describe(model,c) for c in cs]})
    report=dict(complete=True,collision_detection_enabled=True,explicit_contact_pairs=int(model.npair),frames=len(output),tolerance_m=.0001,max_penetration_before_m=float(max(before)),max_penetration_after_m=float(max(after)),frames_with_penetration=len(allissues),interpolated_samples_with_penetration=len(interpolated),max_root_correction_m=float(np.linalg.norm(output[:,:3]-initial[:,:3],axis=1).max()),max_object_correction_m=float(np.linalg.norm(objects['position']-object_initial,axis=1).max()),contacts=allissues,interpolated_contacts=interpolated,passed=not allissues and not interpolated,scope='MuJoCo configured robot collision geoms, fixed scene proxies, background robot convex link meshes and moving object. Default adjacent/welded body exclusions plus bilateral knee-to-ankle-roll exclusions: original convex collision meshes overlap 20.53 mm in the neutral configuration. Human SMPL collisions and continuous-time safety not established; no dynamics validation.')
    (folder/'collision_audit.json').write_text(json.dumps(report,indent=2))
    print('AUDIT', {k:v for k,v in report.items() if k not in ['contacts','interpolated_contacts']},flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--clip',type=int,required=True);parser.add_argument('--include-object-world',action='store_true');parser.add_argument('--appearance-only',action='store_true');args=parser.parse_args()
    old=ROOT/f'eval_videos/demo_reconstruction_v3/clip{args.clip:02d}'
    folder=ROOT/f'eval_videos/demo_reconstruction_v4/clip{args.clip:02d}'
    if args.appearance_only:
        materials(folder,regenerate=False)
        return
    if args.include_object_world:
        if not (folder/'robot_only_collision_audit.json').exists():shutil.copy2(folder/'collision_audit.json',folder/'robot_only_collision_audit.json')
        refine(folder,collision_model(folder))
        return
    if folder.exists():
        raise RuntimeError('Refusing to overwrite candidate; preserve failed trial under a different name first')
    shutil.copytree(old,folder)
    # Relocate absolute v3 asset paths into the independently editable v4 copy.
    for name in ['scene.xml','g1_articulated.xml']:
        p=folder/name;p.write_text(p.read_text().replace(str(old),str(folder)))
    materials(folder);refine(folder,collision_model(folder))

if __name__=='__main__': main()
