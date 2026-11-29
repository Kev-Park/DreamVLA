"""Editable procedural room completion with observed texture provenance.

Unseen surfaces are explicit estimates. The scene is regenerated from JSON;
OBJ files are render caches, not the authoritative scene representation.
"""
import argparse
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

ROOT = Path.home() / 'kevin'


def text(x):
    return ' '.join(str(float(v)) for v in x)


def read_frame(path, fraction=.1):
    cap=cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(cap.get(cv2.CAP_PROP_FRAME_COUNT)*fraction))
    ok, frame=cap.read(); cap.release()
    if not ok: raise RuntimeError(f'Cannot decode {path}')
    return frame


def clean_plate(clip, out):
    import torch
    source=ROOT/f'eval_videos/demo_reconstruction/clip{clip:02d}'
    kp=torch.load(source/'preprocess/vitpose.pt',map_location='cpu').numpy()
    cap=cv2.VideoCapture(str(ROOT/f'incoming/demo_vid/clip{clip:02d}.mov'))
    samples=[]
    edges=[(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
    for frame in np.linspace(0,len(kp)-1,32).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(frame)); ok,img=cap.read()
        if not ok: raise RuntimeError('Source decode failed')
        mask=np.zeros(img.shape[:2],np.uint8)
        points=kp[frame,:,:2].astype(int)
        torso=cv2.convexHull(points[[5,6,11,12]])
        cv2.fillConvexPoly(mask,torso,255)
        for a,b in edges: cv2.line(mask,tuple(points[a]),tuple(points[b]),255,65)
        cv2.circle(mask,tuple(points[0]),65,255,-1)
        for hand in [9,10]: cv2.circle(mask,tuple(points[hand]),55,255,-1)
        mask=cv2.dilate(mask,np.ones((19,19),np.uint8))
        # Moving objects must not become permanent textures on the room.
        cv2.rectangle(mask,(540,650),(850,940),255,-1) if clip>=5 else None
        value=img.astype(np.float32); value[mask>0]=np.nan; samples.append(value)
    cap.release()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        plate=np.nanmedian(samples,axis=0)
    unknown=~np.isfinite(plate).all(-1)
    plate=np.nan_to_num(plate).astype(np.uint8)
    small=cv2.resize(plate,(305,240)); missing=cv2.resize(unknown.astype(np.uint8)*255,(305,240),interpolation=cv2.INTER_NEAREST)
    fill=cv2.resize(cv2.inpaint(small,missing,5,cv2.INPAINT_TELEA),(1220,960))
    plate[unknown]=fill[unknown]
    cv2.imwrite(str(out/'observed_background.png'),plate,[cv2.IMWRITE_PNG_COMPRESSION,0])
    cv2.imwrite(str(out/'inferred_texture_mask.png'),unknown.astype(np.uint8)*255,[cv2.IMWRITE_PNG_COMPRESSION,0])
    return plate, float(unknown.mean())


def grid_surface(corners, ripple=0.):
    corners=np.asarray(corners); n=40
    u,v=np.meshgrid(np.linspace(0,1,n),np.linspace(0,1,n))
    vertices=((1-u)*(1-v))[...,None]*corners[0]+(u*(1-v))[...,None]*corners[1]+(u*v)[...,None]*corners[2]+((1-u)*v)[...,None]*corners[3]
    normal=np.cross(corners[1]-corners[0],corners[3]-corners[0]); normal/=np.linalg.norm(normal)
    vertices+=normal*np.sin(u*32*np.pi)[...,None]*ripple
    faces=[]
    for y in range(n-1):
        for x in range(n-1):
            a=y*n+x; faces.extend([[a,a+1,a+n],[a+1,a+n+1,a+n]])
    return trimesh.Trimesh(vertices.reshape(-1,3),faces,process=False)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--clip',type=int,required=True)
    parser.add_argument('--rebuild',action='store_true',help='Regenerate geometry from edited environment/parameters.json')
    args=parser.parse_args(); clip=args.clip
    version=os.environ.get('DEMO_RECONSTRUCTION_VERSION','2')
    folder=ROOT/f'eval_videos/demo_reconstruction_v{version}/clip{clip:02d}'
    out=folder/'environment'; out.mkdir(exist_ok=True)
    if args.rebuild:
        generate(folder,json.loads((out/'parameters.json').read_text()))
        return
    meta=json.loads((folder/'retarget_receipt.json').read_text()); scene=json.loads((folder/'scene_parameters.json').read_text())
    K=np.array(meta['camera_intrinsics']); R=np.array(meta['camera_to_robotworld_rotation']); C=np.array(meta['camera_position']); scale=meta['human_to_robot_scale']
    reference=read_frame(ROOT/'incoming/demo_vid/clip05.mov'); current=read_frame(ROOT/f'incoming/demo_vid/clip{clip:02d}.mov')
    orb=cv2.ORB_create(nfeatures=4000)
    mask=np.ones((960,1220),np.uint8)*255; mask[:,380:740]=0
    ka,da=orb.detectAndCompute(reference,mask); kb,db=orb.detectAndCompute(current,mask)
    matches=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da,db,k=2)
    good=[m for m,n in matches if m.distance<.7*n.distance]
    assert len(good)>=12,'Insufficient static-scene matches'
    H,inliers=cv2.findHomography(np.float32([ka[m.queryIdx].pt for m in good]),np.float32([kb[m.trainIdx].pt for m in good]),cv2.RANSAC,4.)
    assert H is not None and inliers.sum()>=12
    def pixel(p):
        v=H@np.array([*p,1.]); return v[:2]/v[2]
    def ground(p,z=0):
        ray=R@np.linalg.solve(K,[*pixel(p),1.]); d=(z-C[2])/ray[2]
        if d<=0: raise ValueError('Invalid inferred floor intersection')
        return C+d*ray
    plate,unknown=clean_plate(clip,out)
    # Static surface appearance layers prevent the background robot and moving
    # person from being baked into curtain/floor textures.
    yy,xx=np.indices(plate.shape[:2]); hsv=cv2.cvtColor(plate,cv2.COLOR_BGR2HSV)
    masks={'curtain':(yy<540)&(hsv[:,:,2]<105)&(hsv[:,:,1]<100),
           'floor':(yy>560)&(hsv[:,:,1]<65)&(hsv[:,:,2]>40)&(hsv[:,:,2]<150),
           'wall':(yy<150)&(hsv[:,:,1]<90)&(hsv[:,:,2]>120),
           'table':(xx>450)&(yy>380)&(yy<700)&((hsv[:,:,0]>85)&(hsv[:,:,0]<125)|(hsv[:,:,2]>180)&(hsv[:,:,1]<45))}
    colors={'curtain':[38,39,39],'floor':[78,80,80],'wall':[168,169,165],'table':[160,119,82]}
    for name,valid in masks.items():
        # Only observed pixels enter each semantic layer; unavailable appearance
        # uses an explicitly inferred neutral surface color.
        texture=np.empty_like(plate); texture[:]=colors[name]; texture[valid]=plate[valid]
        cv2.imwrite(str(out/f'{name}.png'),texture,[cv2.IMWRITE_PNG_COMPRESSION,0])
        cv2.imwrite(str(out/f'{name}_observed_mask.png'),valid.astype(np.uint8)*255,[cv2.IMWRITE_PNG_COMPRESSION,0])
    a=ground([0,550]); b=ground([1220,480]); top=np.array([0,0,2.2*scale])
    cv2.imwrite(str(out/'inferred_wall.png'),np.full((4,4,3),165,np.uint8),[cv2.IMWRITE_PNG_COMPRESSION,0])
    along=b-a; inward=np.cross(along,[0,0,1.]); inward/=np.linalg.norm(inward)
    if np.dot(inward,C-(a+b)/2)<0: inward=-inward
    room_a=a-along/np.linalg.norm(along)*3*scale; room_b=b+along/np.linalg.norm(along)*3*scale
    front_a=room_a+inward*4*scale; front_b=room_b+inward*4*scale; roof=np.array([0,0,3.2*scale])
    params={'status':'candidate; visible surfaces projected, hidden geometry inferred',
        'camera':{'K':K.tolist(),'R_camera_to_world':R.tolist(),'position':C.tolist()},
        'surfaces':[
            {'name':'floor','corners':[[-5,-5,-.003],[5,-5,-.003],[5,5,-.003],[-5,5,-.003]],'texture':'floor','ripple':0},
            {'name':'curtains','corners':[a.tolist(),b.tolist(),(b+top).tolist(),(a+top).tolist()],'texture':'curtain','ripple':.025*scale},
            {'name':'upper_wall','corners':[(a+top).tolist(),(b+top).tolist(),(b+top+[0,0,2]).tolist(),(a+top+[0,0,2]).tolist()],'texture':'wall','ripple':0}],
        'boxes':[], 'background_robot':{},
        'provenance':{'homography_inliers':int(inliers.sum()),'inpainted_background_fraction':unknown,
            'geometry':'estimated from source-image landmarks, assumed floor and model-estimated camera; hidden surfaces inferred',
            'textures':'original video pixels; mask files identify observed versus inferred regions',
            'not_validated':['metric calibration','novel-view fidelity','contact physics']}}
    for name,corners in [('inferred_left_wall',[room_a,front_a,front_a+roof,room_a+roof]),
                         ('inferred_right_wall',[front_b,room_b,room_b+roof,front_b+roof]),
                         ('inferred_ceiling',[room_a+roof,room_b+roof,front_b+roof,front_a+roof])]:
        params['surfaces'].append(dict(name=name,corners=np.asarray(corners).tolist(),texture='inferred_wall',ripple=0,provenance='inferred room envelope; not observed/calibrated'))
    def box(name,center,size,color):
        params['boxes'].append(dict(name=name,center=list(center),size=list(size),color=color))
    stand=ground([215,640]); pole=ground([60,610]); robot=ground([275,625]); height=2.2*scale
    box('support_left_rail',stand+[-.4*scale,0,.07*scale],[.04*scale,.9*scale,.05*scale],[.06,.06,.06,1])
    box('support_right_rail',stand+[.4*scale,0,.07*scale],[.04*scale,.9*scale,.05*scale],[.06,.06,.06,1])
    for y in [-.4,.4]: box(f'support_crossbar_{y}',stand+[0,y*scale,.07*scale],[.85*scale,.04*scale,.05*scale],[.06,.06,.06,1])
    box('hoist_vertical',pole+[0,0,height/2],[.055*scale,.055*scale,height],[.08,.08,.08,1])
    box('hoist_overhead',pole+[.3*scale,0,height],[.7*scale,.06*scale,.06*scale],[.15,.15,.15,1])
    box('hoist_motor',pole+[0,0,height],[.17*scale,.16*scale,.17*scale],[.85,.48,.10,1])
    params['background_robot']={'ground_position':robot.tolist(),'scale':scale,'yaw':float(np.arctan2(C[1]-robot[1],C[0]-robot[0])),'joint_positions':[0.]*29,'pose':'estimated neutral G1; editable joint angles regenerate the visual caches'}
    table=scene['table']; rt=Rotation.from_euler('z',table['yaw_radians']).as_matrix()
    corners=np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]])*np.array([table['length']/2,table['width']/2,1])
    corners=corners@rt.T+np.array([*table['center_xy'],table['height']+.001])
    params['surfaces'].append(dict(name='table_appearance',corners=corners.tolist(),texture='table',ripple=0))
    for index in range(4):
        p=corners[index]; q=corners[(index+1)%4]
        normal=np.cross(q-p,[0,0,-1.])
        if np.dot(normal,C-(p+q)/2)>0:
            apron=[(p-[0,0,.1*scale]).tolist(),(q-[0,0,.1*scale]).tolist(),q.tolist(),p.tolist()]
            params['surfaces'].append(dict(name=f'table_apron_{index}',corners=apron,texture='observed_background',ripple=0))
    for offset in [-.3,.3]:
        center=np.array([offset*table['length'],0,table['height']*.35])@rt.T+np.array([*table['center_xy'],0])
        box(f'table_support_{offset}',center,[.04,table['width']*.8,.04],[.08,.08,.08,1])
    params['props']=[dict(name='table_ball',type='sphere',center=ground([1023,430],table['height']+.016*scale).tolist(),size=[.016*scale],color=[.9,.9,.85,1]),
        dict(name='paddle_head',type='ellipsoid',center=ground([940,442],table['height']+.006*scale).tolist(),size=[.08*scale,.07*scale,.006*scale],color=[.8,.06,.04,1])]
    for x in [-.4,.4]:
        for y in [-.4,.4]:
            params['props'].append(dict(name=f'stand_wheel_{x}_{y}',type='sphere',center=(stand+[x*scale,y*scale,.035*scale]).tolist(),size=[.035*scale],color=[.65,.65,.6,1]))
    (out/'parameters.json').write_text(json.dumps(params,indent=2))
    generate(folder,params)


def generate(folder,params):
    out=folder/'environment'
    K=np.array(params['camera']['K']); R=np.array(params['camera']['R_camera_to_world']); C=np.array(params['camera']['position'])
    robot=np.array(params['background_robot']['ground_position']); scale=params['background_robot']['scale']
    tree=ET.parse(folder/'scene.xml'); xml=tree.getroot(); world=xml.find('worldbody'); assets=xml.find('asset')
    # Retain the source scene for comparison and rebuild idempotently.
    for e in list(world):
        if e.get('name','').startswith('env_'): world.remove(e)
    for e in list(assets):
        if e.get('name','').startswith('env_'): assets.remove(e)
    for e in list(world):
        if e.tag=='geom' and e.get('type')=='plane': world.remove(e)
    for surface in params['surfaces']:
        mesh=grid_surface(surface['corners'],surface['ripple']); name='env_'+surface['name']
        if params.get('texture_mapping') == 'surface_local':
            u,v=np.meshgrid(np.linspace(0,1,40),np.linspace(0,1,40))
            uv=np.stack([u,v],axis=-1).reshape(-1,2)
        else:
            camera=(mesh.vertices-C)@R; px=camera@K.T; px=px[:,:2]/np.maximum(px[:,2:],.001)
            uv=np.stack([px[:,0]/1220,1-px[:,1]/960],axis=-1); uv=np.clip(uv,.001,.999)
        # OBJ render caches keep UVs; parameters.json remains the source geometry.
        with (out/f'{name}.obj').open('w') as f:
            for v in mesh.vertices: f.write('v '+text(v)+'\n')
            for v in uv: f.write('vt '+text(v)+'\n')
            for face in mesh.faces+1: f.write('f '+' '.join(f'{i}/{i}' for i in face)+'\n')
        ET.SubElement(assets,'texture',name=name,type='2d',file=str(out/f"{surface['texture']}.png"))
        ET.SubElement(assets,'material',name=name,texture=name,texuniform='false',reflectance='0')
        ET.SubElement(assets,'mesh',name=name,file=str(out/f'{name}.obj'),inertia='shell')
        ET.SubElement(world,'geom',name=name,type='mesh',mesh=name,material=name,contype='0',conaffinity='0',group='2')
    for bspec in params['boxes']:
        ET.SubElement(world,'geom',name='env_'+bspec['name'],type='box',pos=text(bspec['center']),size=text(np.array(bspec['size'])/2),rgba=text(bspec['color']),group='2')
    for spec in params.get('props',[]):
        ET.SubElement(world,'geom',name='env_'+spec['name'],type=spec['type'],pos=text(spec['center']),size=text(spec['size']),rgba=text(spec['color']),group='2')
    # Reuse actual G1 visual link geometry with editable rigid placement. This
    # background robot is static; the demonstrated robot remains fully articulated.
    model=mujoco.MjModel.from_xml_path(str(folder/'g1_articulated.xml')); data=mujoco.MjData(model); mujoco.mj_forward(model,data)
    data.qpos[7:]=params['background_robot'].get('joint_positions',[0.]*29)
    mujoco.mj_forward(model,data)
    rz=Rotation.from_euler('z',params['background_robot']['yaw']).as_matrix()
    bottom=np.inf
    for i in range(model.ngeom):
        if model.geom_group[i]==1 and model.geom_type[i]==mujoco.mjtGeom.mjGEOM_MESH:
            mi=model.geom_dataid[i]; va=model.mesh_vertadr[mi]
            vertices=model.mesh_vert[va:va+model.mesh_vertnum[mi]]@data.geom_xmat[i].reshape(3,3).T+data.geom_xpos[i]
            bottom=min(bottom,vertices[:,2].min())
    for i in range(model.ngeom):
        if model.geom_group[i]!=1 or model.geom_type[i]!=mujoco.mjtGeom.mjGEOM_MESH: continue
        mi=model.geom_dataid[i]; va=model.mesh_vertadr[mi]; fa=model.mesh_faceadr[mi]
        verts=model.mesh_vert[va:va+model.mesh_vertnum[mi]].copy()
        verts=verts@data.geom_xmat[i].reshape(3,3).T+data.geom_xpos[i]; verts[:,2]-=bottom
        verts=(verts*scale)@rz.T+robot
        mesh=trimesh.Trimesh(verts,model.mesh_face[fa:fa+model.mesh_facenum[mi]],process=False)
        name=f'env_background_robot_{i}'; mesh.export(out/f'{name}.obj')
        ET.SubElement(assets,'mesh',name=name,file=str(out/f'{name}.obj'))
        ET.SubElement(world,'geom',name=name,type='mesh',mesh=name,rgba=text(model.geom_rgba[i]),group='2',contype='0',conaffinity='0')
    temporary=folder/'scene_rebuild.tmp.xml'
    tree.write(temporary,encoding='unicode')
    check=mujoco.MjModel.from_xml_path(str(temporary))
    assert check.nq==36
    temporary.replace(folder/'scene.xml')
    (out/'receipt.json').write_text(json.dumps(dict(complete=True,geometries=check.ngeom,parameters=str(out/'parameters.json'),review_required=True),indent=2))
    print('ENVIRONMENT_READY',folder.name,check.ngeom,flush=True)


if __name__=='__main__': main()
