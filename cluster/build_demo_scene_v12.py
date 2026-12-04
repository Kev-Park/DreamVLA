"""Connected semantic assemblies and source-outline fitting, without photo projection.

Scene geometry is an editable parameter graph. SAM 3D proposals are separate,
traceable evidence, never silently promoted to physical ground truth.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

os.environ.setdefault('MUJOCO_GL', 'egl')
import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from fit_demo_appearance_v11 import render
from reconstruct_demo_environment import grid_surface, text

BASE = Path.home()/'kevin/eval_videos'
OUT = BASE/'demo_reconstruction_v12'
ANNOTATIONS = Path(__file__).with_name('demo_v12_annotations.json')


def write(path, value):
    path.write_text(json.dumps(value, indent=2))


def project(points, meta):
    cam=(np.asarray(points)-meta['camera_position'])@np.array(meta['camera_to_robotworld_rotation'])
    uv=cam@np.array(meta['camera_intrinsics']).T
    assert np.all(cam[...,2]>0)
    return uv[...,:2]/uv[...,2:]


def ground(pixel, z, meta):
    c=np.array(meta['camera_position'])
    ray=np.array(meta['camera_to_robotworld_rotation'])@np.linalg.solve(np.array(meta['camera_intrinsics']),[*pixel,1.])
    return c+ray*((z-c[2])/ray[2])


def corners(x, z):
    center=np.array([x[0],x[1],z]); r=Rotation.from_euler('z',x[2]).as_matrix()
    return np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]])*np.array([x[3],x[4],1])@r.T+center


def line_distance(p, a, b):
    v=np.array(b)-a;return ((p-np.array(a))@np.array([-v[1],v[0]]))/np.linalg.norm(v)


def fit_table(scene, meta, ann):
    t=scene['table'];z=t['height']+.001
    initial=np.array([*t['center_xy'],t['yaw_radians'],t['length']/2,t['width']/2])
    uv=project(corners(initial,z),meta)
    near=int(np.argmin(np.linalg.norm(uv-ann['near_left'],axis=1)))
    far=int(np.argmin(np.linalg.norm(uv-ann['far_left'],axis=1)))
    assert (near-far)%4 in (1,3)
    near_other=next(i for i in [(near-1)%4,(near+1)%4] if i!=far)
    far_other=next(i for i in [(far-1)%4,(far+1)%4] if i!=near)
    def residual(x):
        q=project(corners(x,z),meta)
        return np.r_[q[near]-ann['near_left'], q[far]-ann['far_left'],
                     line_distance(q[near_other],ann['near_left'],ann['near_edge_exit']),
                     line_distance(q[far_other],ann['far_left'],ann['far_edge_exit']),
                     (x[3]/x[4]-2.74/1.525)*250,
                     (x[3:]/initial[3:]-1)*100]
    lower=initial-np.array([.25,.25,.35,.05,.03]);upper=initial+np.array([.25,.25,.35,.05,.03])
    fit=least_squares(residual,initial,bounds=(lower,upper),max_nfev=200)
    return fit.x,dict(initial=initial.tolist(),fitted=fit.x.tolist(),pixel_residual_before=residual(initial)[:6].tolist(),pixel_residual_after=residual(fit.x)[:6].tolist(),height_preserved=z,scale_status='Inherited estimated G1-scaled room; not metric calibration',annotation_provenance='demo_v12_annotations.json',semantic_constraint='Dimensions bounded within 6 percent of prior and strong table aspect-ratio prior; residual mismatch retained rather than shrinking furniture')


def prepare(clip):
    src=BASE/f'demo_reconstruction_v10/clip{clip:02d}';dst=OUT/src.name
    dst.mkdir(exist_ok=False);(dst/'environment').mkdir()
    for name in ['scene.xml','scene_parameters.json','scene_inventory.json','retarget_receipt.json','g1_articulated.xml','human_parameters.npz','g1_motion.npz','object_motion.npz']:
        shutil.copy2(src/name,dst/name)
    # No mutable file in this candidate aliases a previous candidate.
    for file in (src/'environment').iterdir():
        if file.is_file():shutil.copy2(file,dst/'environment'/file.name)
    for name in ['source_start.png','observed_background.png','background_valid.png','dense_motion_alignment.npz']:
        shutil.copy2(BASE/f'demo_reconstruction_v11/{src.name}'/name,dst/name)
    tree=ET.parse(dst/'scene.xml')
    for e in tree.getroot().iter():
        file=e.get('file')
        if file and '/environment/' in file:e.set('file',str(dst/'environment'/Path(file).name))
    return src,dst,tree


def export_surface(surface, env, assets):
    name='env_'+surface['name'];mesh=grid_surface(surface['corners'],surface.get('ripple',0))
    u,v=np.meshgrid(np.linspace(0,1,40),np.linspace(0,1,40))
    repeat=np.ones(2)
    if 'pbr' in surface:
        c=np.array(surface['corners']);repeat=np.array([np.linalg.norm(c[1]-c[0]),np.linalg.norm(c[3]-c[0])])/surface['pbr']['meters_per_tile']
    path=env/(name+'.obj')
    with path.open('w') as f:
        for p in mesh.vertices:f.write('v '+text(p)+'\n')
        for uv in np.stack([u,v],-1).reshape(-1,2)*repeat:f.write('vt '+text(uv)+'\n')
        for face in mesh.faces+1:f.write('f '+' '.join(f'{i}/{i}' for i in face)+'\n')
    assets.find(f"mesh[@name='{name}']").set('file',str(path))
    assets.find(f"texture[@name='{name}']").set('file',str(env/(surface['texture']+'.png')))


def intrinsic_materials(params, tree, folder):
    env=folder/'environment';assets=tree.getroot().find('asset');rng=np.random.default_rng(12)
    # Small stationary surface variation, never pixels projected from the room.
    for kind,target,contrast in [('floor',[78,80,78],.08),('cloth',[40,44,44],.10),('metal',[40,42,43],.04)]:
        source=cv2.imread(str(env/f'v7_{kind}.png')).astype(float)
        ratio=source.mean(-1)/max(source.mean(),1)
        result=np.clip((1+contrast*(ratio-1))[...,None]*np.array(target[::-1]),0,255).astype(np.uint8)
        cv2.imwrite(str(env/f'v12_{kind}.png'),result)
        tex=assets.find(f"texture[@name='v7_{kind}']")
        if tex is not None:tex.set('file',str(env/f'v12_{kind}.png'))
        for spec in params['material_geometries'].values():
            if spec['basecolor']==f'v7_{kind}.png':spec['basecolor']=f'v12_{kind}.png'
    y,x=np.mgrid[:1024,:1024]
    table=np.broadcast_to(np.array([151,126,97],np.uint8),(1024,1024,3)).copy()
    table[(x<7)|(x>1016)|(y<10)|(y>1013)|(abs(y-512)<2)]=235
    cv2.imwrite(str(env/'v12_table.png'),table)
    apron=np.full((128,1024,3),22,np.uint8)
    cv2.putText(apron,'JOOLA',(48,90),cv2.FONT_HERSHEY_SIMPLEX,2.0,(220,220,215),4,cv2.LINE_AA)
    cv2.imwrite(str(env/'v12_apron.png'),apron)
    for s in params['surfaces']:
        if s['name']=='floor' or 'curtain' in s['name']:
            kind='floor' if s['name']=='floor' else 'cloth'
            s['texture']='v12_'+kind
            s['pbr']['basecolor']=f'v12_{kind}.png'
            # Broad folds are geometry, so their parallax and shading vary with view.
            if 'curtain' in s['name']:s['ripple']=max(s.get('ripple',0),.012)
        elif s['name']=='table_appearance':s['texture']='v12_table';s.pop('pbr',None)
        elif 'apron' in s['name']:s['texture']='v12_apron';s.pop('pbr',None)
        s['appearance_provenance']='Surface-local material approximation; no scene-photo projection'
        export_surface(s,env,assets)


def rebuild_stand(tree,params,meta,ann):
    root=tree.getroot();world=root.find('worldbody');removed=[]
    tokens=('support_left_rail','support_right_rail','support_crossbar','stand_wheel','hoist','sling','suspension','caster','mast_')
    for e in list(world):
        if e.tag=='geom' and any(t in e.get('name','') for t in tokens):removed.append(e.get('name'));world.remove(e)
    contact=root.find('contact')
    if contact is not None:
        for e in list(contact):
            if e.get('geom1') in removed or e.get('geom2') in removed:contact.remove(e)
    for n in removed:params['material_geometries'].pop(n,None)
    z=.065;target=np.array(ann['base_corners']);points=np.array([ground(p,z,meta) for p in target]);center=points.mean(0)
    a=points[1]-points[0];b=points[3]-points[0]
    x0=np.array([*center[:2],np.arctan2(a[1],a[0]),np.linalg.norm(a)/2,np.linalg.norm(b)/2])
    fit=least_squares(lambda x:(project(corners(x,z),meta)-target).ravel(),x0,max_nfev=200)
    nodes=corners(fit.x,z);a,b,c,d=nodes
    # Mast anchors onto the nearest point on the rear crossmember.
    foot=ground(ann['mast_foot'],z,meta);v=d-a;u=np.clip(np.dot(foot-a,v)/np.dot(v,v),0,1);foot=a+u*v
    body=ET.SubElement(world,'body',name='v12_mobile_stand');parts=[];joints=[]
    def rod(name,p,q,r=.018,color='.035 .04 .04 1',parent=None):
        ET.SubElement(body,'geom',name='v12_'+name,type='capsule',fromto=text([*p,*q]),size=str(r),rgba=color,group='2')
        parts.append(dict(name=name,kind='capsule',start=np.asarray(p).tolist(),end=np.asarray(q).tolist(),radius=r,parent=parent))
        if parent:joints.append(dict(child=name,parent=parent,shared_endpoint=np.asarray(p).tolist()))
    rod('base_rear',a,d)
    rod('base_left',a,b,parent='base_rear');rod('base_right',d,c,parent='base_rear')
    rod('base_front',b,c,parent='base_left')
    # Vertical mast physically begins inside the crossmember and connects boom.
    height_fit=least_squares(lambda h:project([foot+[0,0,h[0]]],meta)[0]-ann['mast_center_at_height'],[1.15],bounds=([.4],[2.2]))
    top=foot+[0,0,height_fit.x[0]]
    rod('mast',foot,top,.025,parent='base_rear')
    winch=top+[0,0,-.065]
    ET.SubElement(body,'geom',name='v12_winch',type='cylinder',pos=text(winch),quat=text(Rotation.from_euler('x',np.pi/2).as_quat()[[3,0,1,2]]),size='.055 .035',rgba='.85 .40 .045 1',group='2')
    parts.append(dict(name='winch',kind='cylinder',center=winch.tolist(),radius=.055,halfwidth=.035,parent='mast'))
    old_tip=ground(ann['boom_tip'],top[2]+.40,meta)
    rod('boom',top,old_tip,.025,parent='mast')
    # The hook hangs vertically; an inferred rigid jib extension supports it.
    hook=ground([260,157],top[2]-.02,meta);suspend=hook.copy();suspend[2]=old_tip[2]
    rod('jib',old_tip,suspend,.014,parent='boom');rod('cable',suspend,hook,.004,parent='jib')
    rod('hook',hook,hook+[0,0,-.09],.009,'.55 .08 .07 1',parent='cable')
    for i,p in enumerate(nodes):
        axle=p.copy();axle[2]=.030
        rod(f'caster_fork_{i}',p,axle,.010,'.38 .39 .38 1',parent='base_rear' if i in [0,3] else 'base_front')
        quat=Rotation.from_euler('x',np.pi/2).as_quat()[[3,0,1,2]]
        ET.SubElement(body,'geom',name=f'v12_wheel_{i}',type='cylinder',pos=text(axle),quat=text(quat),size='.030 .012',rgba='.6 .6 .56 1',group='2')
        parts.append(dict(name=f'wheel_{i}',kind='cylinder',center=axle.tolist(),radius=.030,halfwidth=.012,parent=f'caster_fork_{i}'))
    # Endpoint membership checks are geometrical, not a dynamics certificate.
    named={p['name']:p for p in parts};errors=[]
    for j in joints:
        p=np.array(j['shared_endpoint']);parent=named[j['parent']];s=np.array(parent['start']);v=np.array(parent['end'])-s
        u=np.clip(np.dot(p-s,v)/np.dot(v,v),0,1);gap=max(0,float(np.linalg.norm(p-s-u*v))-parent['radius'])
        errors.append(dict(child=j['child'],parent=j['parent'],attachment_gap_m=gap))
    assert max(e['attachment_gap_m'] for e in errors)<1e-6
    return dict(category='mobile robot hoist',parameters=fit.x.tolist(),parts=parts,connections=errors,removed_legacy_geometries=removed,source_base_pixels=target.tolist(),fitted_base_pixels=project(nodes,meta).tolist(),base_corner_rmse_px=float(np.sqrt(np.mean((project(nodes,meta)-target)**2))),notes='Connected inferred assembly fitted to annotated source; no load-bearing, stability, or collision-free certificate')


def masks_and_inputs(folder,ann):
    im=cv2.imread(str(folder/'source_start.png'));directory=OUT/'sam3d_inputs';directory.mkdir(exist_ok=True)
    cv2.imwrite(str(directory/'source_clip01.png'),im)
    for item in ann['sam3d_objects']:
        mask=np.zeros(im.shape[:2],np.uint8)
        for poly in item.get('polygons',[]):cv2.fillPoly(mask,[np.array(poly,np.int32)],255)
        if item.get('strokes_from'):
            for stroke in ann[item['strokes_from']]['mask_strokes']:cv2.polylines(mask,[np.array(stroke['points'],np.int32)],False,255,stroke['width'])
        cv2.imwrite(str(directory/(item['name']+'_mask.png')),mask)
    write(directory/'manifest.json',dict(image='source_clip01.png',objects=ann['sam3d_objects'],annotations=str(ANNOTATIONS.name),mask_status='Approximate manually seeded source masks; not SAM 3 segmentations; user review required'))


def build(clip):
    source,folder,tree=prepare(clip);root=tree.getroot();params=json.loads((source/'environment/parameters.json').read_text());meta=json.loads((folder/'retarget_receipt.json').read_text());scene=json.loads((folder/'scene_parameters.json').read_text());ann=json.loads(ANNOTATIONS.read_text())
    # Fit canonical clip, then apply its edit through existing clip transforms.
    canonical_meta=json.loads((BASE/'demo_reconstruction_v10/clip01/retarget_receipt.json').read_text())
    canonical_scene=json.loads((BASE/'demo_reconstruction_v10/clip01/scene_parameters.json').read_text())
    fitted,table_report=fit_table(canonical_scene,canonical_meta,ann['table'])
    old=canonical_scene['table'];oldr=Rotation.from_euler('z',old['yaw_radians']).as_matrix();newr=Rotation.from_euler('z',fitted[2]).as_matrix()
    scale=np.array([fitted[3]/(old['length']/2),fitted[4]/(old['width']/2),1.])
    tr=params['shared_scene'];cr=np.array(tr['rotation']);cs=tr['scale'];ct=np.array(tr['translation'])
    def edit_world(points):
        p=(np.asarray(points)-ct)@cr/cs
        local=(p-np.array([*old['center_xy'],0]))@oldr
        new=(local*scale)@newr.T+np.array([fitted[0],fitted[1],0])
        return new@cr.T*cs+ct
    table=root.find("./worldbody/body[@name='demo_table']");table.set('pos',text(edit_world(np.array([*scene['table']['center_xy'],0]))));table.set('euler',text([0,0,scene['table']['yaw_radians']+fitted[2]-old['yaw_radians']]))
    for g in table.findall('geom'):
        if g.get('pos'):g.set('pos',text(np.fromstring(g.get('pos'),sep=' ')*scale))
        if g.get('size'):g.set('size',text(np.fromstring(g.get('size'),sep=' ')*scale))
    # Accessories and undercarriage belong to the table's frame, not independent
    # image-space placements. Carry the whole assembly through the same edit.
    graph=json.loads((BASE/'demo_reconstruction_v8/shared_scene.json').read_text())
    equipment={'v6_'+p['name'] for p in graph['parts'] if p['assembly']=='table_and_equipment'}
    delta=cr@newr@oldr.T@cr.T
    affine=cr@newr@np.diag(scale)@oldr.T@cr.T
    for g in root.findall('./worldbody/geom'):
        if g.get('name') not in equipment:continue
        if g.get('fromto'):g.set('fromto',text(edit_world(np.fromstring(g.get('fromto'),sep=' ').reshape(2,3)).ravel()))
        elif g.get('pos'):
            g.set('pos',text(edit_world(np.fromstring(g.get('pos'),sep=' '))))
            orientation=Rotation.from_quat(np.fromstring(g.get('quat','1 0 0 0'),sep=' ')[[1,2,3,0]]).as_matrix()
            g.set('quat',text(Rotation.from_matrix(delta@orientation).as_quat()[[3,0,1,2]]))
            sz=np.fromstring(g.get('size'),sep=' ')
            if len(sz)==3:g.set('size',text(sz*np.linalg.norm(affine@orientation,axis=0)))
    for surface in params['surfaces']:
        if 'table' in surface['name']:surface['corners']=edit_world(surface['corners']).tolist()
    # The stand fit is computed in each clip through transformed camera calibration.
    transformed_meta=copy.deepcopy(canonical_meta)
    transformed_meta['camera_position']=(np.array(canonical_meta['camera_position'])@cr.T*cs+ct).tolist()
    transformed_meta['camera_to_robotworld_rotation']=(cr@np.array(canonical_meta['camera_to_robotworld_rotation'])).tolist()
    stand=rebuild_stand(tree,params,transformed_meta,ann['mobile_stand'])
    intrinsic_materials(params,tree,folder)
    scene['table'].update(center_xy=edit_world(np.array([*scene['table']['center_xy'],0]))[:2].tolist(),yaw_radians=scene['table']['yaw_radians']+fitted[2]-old['yaw_radians'],length=scene['table']['length']*scale[0],width=scene['table']['width']*scale[1])
    scene['v12_edit']='Table assembly silhouette fit; physical scale remains estimated; contacts require reaudit'
    write(folder/'scene_parameters.json',scene)
    tree.write(folder/'scene.xml',encoding='unicode');write(folder/'environment/parameters.json',params)
    image,seg,model=render(tree,meta,folder);cv2.imwrite(str(folder/'source_view_after.png'),image)
    valid=cv2.imread(str(folder/'background_valid.png'),0)>0;observed=cv2.imread(str(folder/'observed_background.png'))
    rgb_mae=float(np.abs(image.astype(float)-observed)[valid].mean())
    metrics={}
    if clip==1:
        masks_and_inputs(folder,ann)
        target=np.zeros(valid.shape,np.uint8);cv2.fillPoly(target,[np.array(ann['table']['visible_polygon'],np.int32)],1)
        gid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'env_table_appearance');prediction=seg[...,0]==gid
        # Exclude foreground and uncertain temporal-background pixels, identically.
        intersection=(prediction&(target>0)&valid).sum();union=((prediction|(target>0))&valid).sum()
        metrics['table_visible_mask_iou']=float(intersection/max(union,1))
        prior_image,prior_seg,prior_model=render(ET.parse(BASE/'demo_reconstruction_v11/clip01/scene.xml'),meta,folder)
        prior_id=mujoco.mj_name2id(prior_model,mujoco.mjtObj.mjOBJ_GEOM,'env_table_appearance')
        prior=prior_seg[...,0]==prior_id
        metrics['table_visible_mask_iou_v11']=float((prior&(target>0)&valid).sum()/max(((prior|(target>0))&valid).sum(),1))
        overlay=cv2.imread(str(folder/'source_start.png'))
        for mask,color in [(target,(0,255,255)),(prediction.astype(np.uint8),(255,0,255))]:
            contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(overlay,contours,-1,color,2)
        cv2.imwrite(str(folder/'silhouette_overlay.png'),overlay)
        cv2.imwrite(str(folder/'table_target_mask.png'),target*255)
    hashes={}
    for name in ['human_parameters.npz','g1_motion.npz','object_motion.npz']:
        hashes[name]=hashlib.sha256((folder/name).read_bytes()).hexdigest();assert hashes[name]==hashlib.sha256((source/name).read_bytes()).hexdigest()
    write(folder/'semantic_assembly.json',stand);write(folder/'table_outline_fit.json',table_report)
    report=dict(clip=clip,complete=True,static_background_mae=rgb_mae,outline_metrics=metrics,motion_sha256=hashes,geometry_changed=True,motion_changed=False,photo_projection_used=False,sam3d_status='Inputs prepared; proposals pending runtime',limitations=['Agent-annotated masks require review','Metric scale inherited, not measured','No motion/contact optimization in this scene stage','Scene changes require collision reaudit','Novel-view fidelity requires user review'])
    write(folder/'v12_receipt.json',report);print(json.dumps(report),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--clip',type=int);args=parser.parse_args()
    OUT.mkdir(exist_ok=True);shutil.copy2(ANNOTATIONS,OUT/ANNOTATIONS.name)
    shutil.copy2(BASE/'demo_reconstruction_v8/shared_scene.json',OUT/'shared_scene.json')
    reports=[]
    for c in ([args.clip] if args.clip else range(1,7)):reports.append(build(c))
    write(OUT/'v12_summary.json',reports)


if __name__=='__main__':main()
