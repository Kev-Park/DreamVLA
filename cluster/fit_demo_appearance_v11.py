"""Source-observed surface appearance pilot and full-resolution evidence audit.

Keep physical geometry and motions fixed. Texture fitting is visibility-masked;
unknown surfaces retain the prior material. This is one stage of reconstruction,
not a claim of recovered objects, lighting, physics, or sim-to-real performance.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import xml.etree.ElementTree as ET

os.environ.setdefault('MUJOCO_GL','egl')
import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from demo_source_evidence import evidence,project

ROOT=Path.home()/'kevin'
OUT=ROOT/'eval_videos/demo_reconstruction_v11'


def save(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)


def prepare(clip):
    source=ROOT/f'eval_videos/demo_reconstruction_v10/clip{clip:02d}'
    dest=OUT/source.name;dest.mkdir(exist_ok=False)
    for name in ['human_parameters.npz','g1_motion.npz','object_motion.npz','retarget_receipt.json',
                 'scene.xml','scene_parameters.json','scene_inventory.json','g1_articulated.xml']:
        shutil.copy2(source/name,dest/name)
    env=dest/'environment';env.mkdir()
    for f in (source/'environment').iterdir():
        if f.name=='parameters.json':shutil.copy2(f,env/f.name)
        else:(env/f.name).symlink_to(f.resolve(),target_is_directory=f.is_dir())
    tree=ET.parse(dest/'scene.xml')
    for e in tree.getroot().iter():
        file=e.get('file')
        if file and '/environment/' in file:e.set('file',str(env/Path(file).name))
    tree.write(dest/'scene.xml',encoding='unicode')
    return source,dest


def render(tree,meta,folder):
    tree=ET.ElementTree(ET.fromstring(ET.tostring(tree.getroot())))
    root=tree.getroot();world=root.find('worldbody');K=np.array(meta['camera_intrinsics'])
    assert np.allclose(K[:2,2],[610,480]) and np.isclose(K[0,0],K[1,1]),'Off-center calibration needs explicit intrinsics camera'
    quat=Rotation.from_matrix(np.array(meta['camera_to_robotworld_rotation'])@np.diag([1.,-1,-1])).as_quat()[[3,0,1,2]]
    ET.SubElement(world,'camera',name='source_evidence_camera',pos=' '.join(map(str,meta['camera_position'])),
                  quat=' '.join(map(str,quat)),fovy=str(np.degrees(2*np.arctan(960/(2*K[1,1])))))
    model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    model.vis.global_.offwidth=1220;model.vis.global_.offheight=960
    # ID-color segmentation must not blend neighboring IDs through MSAA.
    model.vis.quality.offsamples=0
    data=mujoco.MjData(model);data.qpos[:]=np.load(folder/'g1_motion.npz')['qpos'][0]
    objects=np.load(folder/'object_motion.npz');data.mocap_pos[0]=objects['position'][0];data.mocap_quat[0]=objects['quaternion_wxyz'][0]
    # Dynamic subjects are excluded; static background robot/equipment stays.
    for g in range(model.ngeom):
        b=int(model.geom_bodyid[g]);name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,b) or ''
        if name=='demo_object' or model.body_rootid[b]!=0 and model.body_dofnum[model.body_rootid[b]]>0:
            model.geom_rgba[g,3]=0
    mujoco.mj_forward(model,data)
    renderer=mujoco.Renderer(model,height=960,width=1220)
    try:
        renderer.update_scene(data,camera='source_evidence_camera');rgb=renderer.render().copy()
        renderer.enable_segmentation_rendering();renderer.update_scene(data,camera='source_evidence_camera')
        for index in range(renderer.scene.ngeom):
            if renderer.scene.geoms[index].segid>=0:renderer.scene.geoms[index].segid=index
        seg=renderer.render().copy()
        renderer.disable_segmentation_rendering()
    finally:renderer.close()
    return cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),seg,model


def run(clip):
    source,folder=prepare(clip)
    plate,valid,frames,masks,test,alignment=evidence(ROOT,clip,folder)
    tree=ET.parse(folder/'scene.xml');root=tree.getroot();meta=json.loads((folder/'retarget_receipt.json').read_text())
    baseline,seg,model=render(tree,meta,folder)
    cv2.imwrite(str(folder/'source_view_before.png'),baseline)
    params=json.loads((folder/'environment/parameters.json').read_text());selected=[]
    hsv=cv2.cvtColor(plate,cv2.COLOR_BGR2HSV);yy,xx=np.indices(valid.shape)
    # Conservative material-class masks; explicit limitation until SAM masks exist.
    semantic={'floor':(hsv[...,1]<70)&(hsv[...,2]>35)&(hsv[...,2]<165)&(yy>440),
              'curtains':(hsv[...,1]<100)&(hsv[...,2]<115)&(yy<690),
              'table_appearance':((hsv[...,0]>85)&(hsv[...,0]<125)&(hsv[...,1]>45))|((hsv[...,1]<45)&(hsv[...,2]>180))}
    original_params=json.loads(json.dumps(params))
    for surface in params['surfaces']:
        if surface['name'] not in semantic:continue
        name=surface['name'];gid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'env_'+name)
        if gid<0:continue
        visible=(seg[...,0]==gid)&(seg[...,1]==int(mujoco.mjtObj.mjOBJ_GEOM))&valid&semantic[name]
        visible=cv2.erode(visible.astype(np.uint8),np.ones((5,5),np.uint8))>0
        if visible.sum()<100:continue
        corners=np.array(surface['corners']);width=np.linalg.norm(corners[1]-corners[0]);height=np.linalg.norm(corners[3]-corners[0])
        w=int(np.clip(width*512,128,2048));h=int(np.clip(height*512,128,2048))
        v,u=np.mgrid[0:h,0:w];u=u/max(w-1,1);v=1-v/max(h-1,1)
        xyz=((1-u)*(1-v))[...,None]*corners[0]+(u*(1-v))[...,None]*corners[1]+(u*v)[...,None]*corners[2]+((1-u)*v)[...,None]*corners[3]
        normal=np.cross(corners[1]-corners[0],corners[3]-corners[0]);normal/=np.linalg.norm(normal)
        xyz+=normal*np.sin(u*32*np.pi)[...,None]*surface.get('ripple',0.)
        cam=(xyz-np.array(meta['camera_position']))@np.array(meta['camera_to_robotworld_rotation'])
        pixel=project(cam,np.array(meta['camera_intrinsics'])).astype(np.float32)
        alpha=cv2.remap(visible.astype(np.uint8),pixel[...,0],pixel[...,1],cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
        alpha[cam[...,2]<=0]=0
        original=cv2.imread(str(folder/'environment'/(surface['texture']+'.png')))
        # Repeat original material at its prior metric scale in unseen texels.
        tile=surface.get('pbr',{}).get('meters_per_tile')
        if tile:
            fallback=cv2.remap(original,((u*width/tile)%1*(original.shape[1]-1)).astype(np.float32),
                               (((1-v)*height/tile)%1*(original.shape[0]-1)).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        else:fallback=cv2.resize(original,(w,h))
        selected.append(dict(name=name,gid=gid,w=w,h=h,pixel=pixel,alpha=alpha,fallback=fallback,surface=surface,visible=visible))
        # Existing mesh positions stay byte-equivalent; normalize only texture UVs.
        old=folder/'environment'/('env_'+name+'.obj');lines=old.read_text().splitlines()
        uv=np.array([[float(x) for x in line.split()[1:]] for line in lines if line.startswith('vt ')])
        maxima=uv.max(0);idx=0;new=[]
        for line in lines:
            if line.startswith('vt '):line='vt '+' '.join(map(str,uv[idx]/maxima));idx+=1
            new.append(line)
        mesh_path=folder/'environment'/('v11_env_'+name+'.obj');mesh_path.write_text('\n'.join(new)+'\n')
        geom=root.find(".//geom[@name='env_"+name+"']")
        asset=root.find("./asset/mesh[@name='"+geom.get('mesh')+"']");asset.set('file',str(mesh_path))
        texture=root.find("./asset/texture[@name='env_"+name+"']")
        path=folder/'environment'/('v11_'+name+'.png');cv2.imwrite(str(path),np.full((h,w,3),255,np.uint8))
        texture.set('file',str(path))
        surface['texture']='v11_'+name;surface.pop('pbr',None)
        # Viser's surface OBJ name stays stable; a new regular file replaces only
        # this candidate's link, never its immutable source.
        old.unlink();shutil.copy2(mesh_path,old)
    white,_,_=render(tree,meta,folder)
    fitting=[]
    for item in selected:
        p=item['pixel'];alpha=item['alpha']>0
        observed=cv2.remap(plate,p[...,0],p[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        shading=cv2.remap(white.astype(np.float32)/255,p[...,0],p[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        atlas=item['fallback'].copy()
        recovered=np.clip(observed/np.maximum(shading,.15),0,255).astype(np.uint8)
        atlas[alpha]=recovered[alpha]
        cv2.imwrite(str(folder/'environment'/('v11_'+item['name']+'.png')),atlas)
        cv2.imwrite(str(folder/'environment'/('v11_'+item['name']+'_observed.png')),alpha.astype(np.uint8)*255)
        fitting.append(dict(surface=item['name'],observed_atlas_fraction=float(alpha.mean()),source_pixels=int(item['visible'].sum()),
                            method='Fixed source-camera projection onto existing surface UVs; white-render shading compensation',
                            limits='Material-class mask heuristic; source lighting partially baked; no recovered BRDF'))
    tree.write(folder/'scene.xml',encoding='unicode')
    save(folder/'environment/parameters.json',params)
    candidate,after_seg,after_model=render(tree,meta,folder)
    for key in ['geom_size','geom_pos','geom_quat','geom_type','geom_contype','geom_conaffinity','body_pos','body_quat','jnt_range']:
        assert np.array_equal(getattr(model,key),getattr(after_model,key)),key
    assert np.array_equal(seg,after_seg),'Appearance stage changed visible geometry'
    cv2.imwrite(str(folder/'source_view_after.png'),candidate)
    cv2.imwrite(str(folder/'source_view_overlay.png'),cv2.addWeighted(plate,.5,candidate,.5,0))
    heat=np.mean(np.abs(candidate.astype(float)-plate),axis=-1);heat[~valid]=0
    cv2.imwrite(str(folder/'source_view_error.png'),cv2.applyColorMap(np.clip(heat*3,0,255).astype(np.uint8),cv2.COLORMAP_TURBO))
    regions={'all_observed_static':valid}
    regions.update({item['name']:valid&item['visible'] for item in selected})
    metrics={}
    for name,region in regions.items():
        before=[];after=[];counts=[]
        for f in test:
            mask=region&~masks[int(f)]
            if not mask.any():continue
            before.append(float(np.abs(baseline.astype(float)-frames[int(f)])[mask].mean()))
            after.append(float(np.abs(candidate.astype(float)-frames[int(f)])[mask].mean()));counts.append(int(mask.sum()))
        metrics[name]=dict(before_mae_0_255=float(np.average(before,weights=counts)),after_mae_0_255=float(np.average(after,weights=counts)),evaluated_pixel_samples=sum(counts),heldout_frames=len(counts)) if counts else None
    hashes={}
    for name in ['human_parameters.npz','g1_motion.npz','object_motion.npz']:
        hashes[name]=hashlib.sha256((folder/name).read_bytes()).hexdigest()
        assert hashes[name]==hashlib.sha256((source/name).read_bytes()).hexdigest()
    report=dict(complete=True,clip=clip,source='v10',scope='Observed surface appearance pilot and dense alignment audit',
                source_view_metrics=metrics,surfaces=fitting,motion_sha256=hashes,physical_geometry_identical=True,
                human_alignment=alignment['human'],robot_alignment=alignment['robot'],
                limitations=['Geometry and object realism remain v10 approximations','No SAM 3D reconstruction performed',
                             'Fixed-lighting appearance only; novel-view and sim-to-real fidelity unvalidated',
                             'MuJoCo image metrics do not certify Viser PBR appearance','No motion improvement claimed; dense audit exposes residuals'])
    save(folder/'appearance_fit.json',report)
    print('APPEARANCE_COMPLETE',clip,metrics,flush=True)
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);args=p.parse_args()
    OUT.mkdir(exist_ok=True);registry=ROOT/'dline/gpu_slots.json';owner=os.getpid()
    state=dict(complete=False,pid=owner,clips=[],started=time.time());reports=[]
    with (ROOT/'dline/gpu_slots.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);entries=json.loads(registry.read_text())
        assert not any(e['gpu']==args.gpu and Path('/proc',str(e['owner'])).exists() for e in entries)
        registry.write_text(json.dumps(entries+[dict(owner=owner,gpu=args.gpu,mb=2500,study='demo_v11_source_fidelity')]))
    try:
        for c in range(1,7):
            state.update(active_clip=c);save(OUT/'source_fit_controller.json',state)
            reports.append(run(c));state['clips'].append(c);save(OUT/'source_fit_controller.json',state)
        state['complete']=True;save(OUT/'source_fit_summary.json',reports)
    except Exception as exc:
        state['error']=repr(exc);raise
    finally:
        state['finished']=time.time();save(OUT/'source_fit_controller.json',state)
        with (ROOT/'dline/gpu_slots.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);registry.write_text(json.dumps([e for e in json.loads(registry.read_text()) if e['owner']!=owner]))


if __name__=='__main__':main()
