"""Add editable source-view room details to an isolated v5 candidate.

Landmarks describe visible silhouettes; depths and hidden surfaces are estimates.
No motion is changed and prior collision certificates are not carried forward.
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
from reconstruct_demo_environment import read_frame, text, grid_surface

ROOT = Path.home()/'kevin'


def populate(clip):
    source = ROOT/f'eval_videos/demo_reconstruction_v4/clip{clip:02d}'
    folder = ROOT/f'eval_videos/demo_reconstruction_v5/clip{clip:02d}'
    if not folder.exists():
        shutil.copytree(source, folder)
    env = folder/'environment'
    params = json.loads((source/'environment/parameters.json').read_text())
    camera = params['camera']
    K = np.asarray(camera['K']); R = np.asarray(camera['R_camera_to_world']); C = np.asarray(camera['position'])
    # Register landmarks between videos using static image regions only.
    reference = read_frame(ROOT/'incoming/demo_vid/clip01.mov')
    current = read_frame(ROOT/f'incoming/demo_vid/clip{clip:02d}.mov')
    mask = np.full((960,1220),255,np.uint8); mask[:,380:740] = 0
    orb = cv2.ORB_create(nfeatures=4000)
    ka,da = orb.detectAndCompute(reference,mask); kb,db = orb.detectAndCompute(current,mask)
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da,db,k=2)
    good = [m for m,n in matches if m.distance < .7*n.distance]
    H,inliers = cv2.findHomography(np.float32([ka[m.queryIdx].pt for m in good]),np.float32([kb[m.trainIdx].pt for m in good]),cv2.RANSAC,4.)
    assert H is not None and inliers.sum() >= 12
    depth = float(((np.asarray(params['background_robot']['ground_position'])-C)@R)[2])
    def point(pixel, z=depth):
        p = H@np.array([*pixel,1.]); p = p[:2]/p[2]
        return C+R@np.linalg.solve(K,[*p,1.])*z
    tree = ET.parse(source/'scene.xml'); xml = tree.getroot(); world = xml.find('worldbody')
    # Relocate v4 assets to this snapshot before any edits.
    for element in xml.iter():
        if element.get('file'):
            element.set('file',element.get('file').replace(str(source),str(folder)))
    parts = []
    def beam(name,a,b,radius,color,kind='capsule'):
        spec=dict(name=name,type=kind,fromto=[*a,*b],size=[radius],rgba=color)
        parts.append(spec)
    def box(name,center,size,color,quat=None):
        spec=dict(name=name,type='box',pos=list(center),size=(np.asarray(size)/2).tolist(),rgba=color)
        if quat is not None: spec['quat']=list(quat)
        parts.append(spec)
    dark=[.075,.08,.08,1]; steel=[.35,.36,.36,1]; orange=[.88,.43,.045,1]
    # Replace coarse horizontal hoist with its observed angled boom and rigging.
    for element in list(world):
        if element.get('name') in ['env_hoist_overhead','env_hoist_motor']:
            world.remove(element)
    contact = xml.find('contact')
    if contact is not None:
        for pair in list(contact):
            if any(pair.get(key) in ['env_hoist_overhead','env_hoist_motor'] for key in ['geom1','geom2']):
                contact.remove(pair)
    beam('hoist_boom',point([48,170]),point([225,-8]),.035,steel)
    beam('hoist_winch_arm',point([22,132]),point([105,118]),.014,orange)
    box('hoist_winch',point([20,126]),[.12,.09,.13],orange)
    beam('suspension_cable',point([250,0]),point([258,145]),.004,dark)
    box('suspension_block',point([258,158]),[.07,.07,.09],dark)
    for n,a,b in [('sling_left',[255,179],[240,253]),('sling_right',[269,180],[298,253]),('sling_crossbar',[233,258],[301,258])]:
        beam(n,point(a),point(b),.009,[.6,.17,.10,1] if 'crossbar' not in n else dark)
    # Curtain top follows the source silhouette instead of filling the upper wall.
    curtain = next(s for s in params['surfaces'] if s['name']=='curtains')
    corners=np.asarray(curtain['corners']); normal=np.cross(corners[1]-corners[0],[0,0,1.]);normal/=np.linalg.norm(normal)
    def curtain_point(pixel):
        ray=point(pixel)-C
        return C+ray*(np.dot(corners[0]-C,normal)/np.dot(ray,normal))
    corners[3]=curtain_point([0,205]);corners[2]=curtain_point([1220,105])
    curtain['corners']=corners.tolist()
    mesh=grid_surface(corners,curtain['ripple']); u,v=np.meshgrid(np.linspace(0,1,40),np.linspace(0,1,40))
    with (env/'env_curtains.obj').open('w') as f:
        for p in mesh.vertices:f.write('v '+text(p)+'\n')
        for uv in np.stack([u,v],-1).reshape(-1,2):f.write('vt '+text(uv)+'\n')
        for face in mesh.faces+1:f.write('f '+' '.join(f'{i}/{i}' for i in face)+'\n')
    # Distinct depth planes: rigging, curtain rails, and rear wall/ceiling hardware.
    back=depth+.45
    for n,a,b in [('curtain_top_left',[0,205],[450,207]),('curtain_top_right',[710,145],[1130,91]),('curtain_post_right',[1015,102],[1010,490]),('curtain_post_left',[316,202],[316,340])]:
        beam(n,point(a,back),point(b,back),.012,dark)
    for n,a,b in [('ceiling_tray',[0,105],[670,0]),('ceiling_conduit',[0,53],[540,0]),('wall_conduit',[780,0],[780,110]),('light_left',[20,63],[215,85])]:
        beam(n,point(a,back+.6),point(b,back+.6),.009 if 'light' not in n else .018,[.88,.88,.80,1] if 'light' in n else steel)
    for i,x in enumerate([105,750]):
        box(f'ceiling_camera_{i}',point([x,12],back+.6),[.07,.06,.09],dark)
        beam(f'camera_lens_{i}',point([x,12],back+.56),point([x,12],back+.52),.019,[.12,.18,.5,1])
    quat=Rotation.from_matrix(R).as_quat()[[3,0,1,2]]
    wall_depth=max(float(((corners-C)@R)[:,2].max())+.4,back+.9)
    box('rear_wall_completion',point([610,60],wall_depth),[1600*wall_depth/K[0,0],400*wall_depth/K[1,1],.04],[.64,.63,.57,1],quat)
    box('rear_cabinet',point([711,90],back+.4),[.28,.18,.25],[.46,.36,.23,1],quat)
    box('rear_storage_crate',point([165,186],back),[.20,.09,.12],[.12,.19,.19,1],quat)
    # Editable table underframe and paddle handle; dimensions follow fitted table.
    scene=json.loads((folder/'scene_parameters.json').read_text()); table=scene['table']
    rt=Rotation.from_euler('z',table['yaw_radians']).as_matrix(); center=np.array([*table['center_xy'],0])
    def tp(x,y,z):return rt@np.array([x,y,z])+center
    for side in [-1,1]:
        y=side*table['width']*.42
        beam(f'table_red_brace_{side}',tp(-table['length']*.30,y,table['height']*.43),tp(-table['length']*.12,y,table['height']*.88),.012,[.58,.12,.08,1])
        beam(f'table_lower_rail_{side}',tp(-table['length']*.30,y,table['height']*.30),tp(table['length']*.30,y,table['height']*.30),.023,dark)
    paddle=next(p for p in params['props'] if p['name']=='paddle_head'); p=np.array(paddle['center'])
    beam('paddle_handle',p+rt@[-.10,0,0],p+rt@[-.04,0,0],.012,[.60,.44,.25,1])
    for spec in parts:
        attrs={k:(text(v) if isinstance(v,list) else v) for k,v in spec.items()}
        attrs['name']='detail_'+spec['name'];attrs['group']='2'
        ET.SubElement(world,'geom',**attrs)
    params['source_view_details']=dict(parts=parts,landmark_reference='clip01.mov',registration_inliers=int(inliers.sum()),depth_provenance='Estimated depth planes; observed source silhouettes, inferred hidden dimensions',material_provenance='View-independent solid materials; existing surfaces retain UV atlases')
    (env/'parameters.json').write_text(json.dumps(params,indent=2))
    from refine_demo_scene_v4 import materials
    materials(folder,regenerate=False)
    temporary=folder/'scene_detail.tmp.xml';tree.write(temporary,encoding='unicode')
    model=mujoco.MjModel.from_xml_path(str(temporary));assert model.nq==36
    temporary.replace(folder/'scene.xml')
    for name in ['collision_audit.json','human_collision_audit.json']:
        previous=json.loads((folder/name).read_text());previous.update(passed=False,scene_changed=True,scope='Prior v4 report retained for provenance only; v5 geometry needs a fresh collision audit')
        (folder/name).write_text(json.dumps(previous,indent=2))
    (folder/'environment_completion.json').write_text(json.dumps(dict(complete=True,added_parts=len(parts),geometry_count=model.ngeom,motion_changed=False,review_required=True,collision_reaudit_required=True),indent=2))
    print('POPULATED',clip,len(parts),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--clips',nargs='+',type=int,default=list(range(1,7)));args=parser.parse_args()
    for clip in args.clips:populate(clip)
