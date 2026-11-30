"""Appearance-only v7: CC0 material maps in metric surface coordinates.

No collision mesh, joint, pose, object trajectory or camera calibration changes.
MuJoCo previews use albedo/specular; Viser additionally uses normal/ARM maps.
"""
import argparse, hashlib, json, shutil, urllib.request
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import mujoco
import numpy as np

ROOT = Path.home() / 'kevin/eval_videos'
OUT = ROOT / 'demo_reconstruction_v7'
RECIPES = {
    'floor': ('rubber_tiles', 'Diffuse', [57,59,60], 2., .02),
    'cloth': ('denmin_fabric_02', 'Diffuse', [30,31,33], .7, 0.),
    'wall': ('painted_plaster_wall', 'Diffuse', [190,188,176], 2., 0.),
    'wood': ('wood_table', 'Diffuse', [126,103,76], 1., 0.),
    'metal': ('metal_plate', 'Diffuse', [90,94,96], 1., .7),
}

def fetch(url, path):
    if not path.exists():
        request=urllib.request.Request(url,headers={'User-Agent':'EMBER research material reconstruction'})
        with urllib.request.urlopen(request,timeout=90) as r: path.write_bytes(r.read())

def library():
    cache=OUT/'material_sources';cache.mkdir(parents=True,exist_ok=True)
    records={}
    for kind,(asset,color_key,tint,meters,metal) in RECIPES.items():
        meta=cache/(asset+'.json');fetch('https://api.polyhaven.com/files/'+asset,meta)
        spec=json.loads(meta.read_text());maps={}
        for channel,key in [('basecolor',color_key),('normal','nor_gl'),('arm','arm')]:
            entry=spec[key]['1k']['png'];path=cache/(asset+'_'+channel+'.png')
            fetch(entry['url'],path)
            assert hashlib.md5(path.read_bytes()).hexdigest()==entry['md5']
            maps[channel]=dict(path=str(path),url=entry['url'],sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        records[kind]=dict(asset=asset,source='https://polyhaven.com/a/'+asset,license='CC0',maps=maps,meters_per_tile=meters,metallic=metal,tint_rgb=tint,
                           provenance='Matched material approximation, not measured source-room reflectance')
    (OUT/'material_provenance.json').write_text(json.dumps(records,indent=2))
    return records

def build(clip,records):
    source=ROOT/f'demo_reconstruction_v6/clip{clip:02d}';folder=OUT/source.name
    if not folder.exists():
        shutil.copytree(source,folder,ignore=shutil.ignore_patterns('*.mp4','preview_*.png','room_*.png','room_views*','inherited_v5_previews','transfer_verified.json'))
    env=folder/'environment';tree=ET.parse(source/'scene.xml');xml=tree.getroot();assets=xml.find('asset')
    for e in xml.iter():
        if e.get('file'):e.set('file',e.get('file').replace(str(source),str(folder)))
    params=json.loads((source/'environment/parameters.json').read_text());params['material_geometries']={}
    for kind,r in records.items():
        albedo=cv2.imread(r['maps']['basecolor']['path']).astype(float)
        # Preserve measured texture variation, recolor to the source-room class.
        gray=cv2.cvtColor(albedo.astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(float)
        ratio=np.clip(gray/max(np.median(gray),1),.45,1.65)
        if kind=='wall':ratio=1+(ratio-1)*.24  # clean indoor paint, not exterior stains
        out=np.clip(ratio[...,None]*np.array(r['tint_rgb'][::-1]),0,255).astype(np.uint8)
        cv2.imwrite(str(env/f'v7_{kind}.png'),out,[cv2.IMWRITE_PNG_COMPRESSION,0])
        for channel in ['normal','arm']:
            im=cv2.imread(r['maps'][channel]['path']);cv2.imwrite(str(env/f'v7_{kind}_{channel}.png'),im,[cv2.IMWRITE_PNG_COMPRESSION,0])
        ET.SubElement(assets,'texture',name='v7_'+kind,type='2d',file=str(env/f'v7_{kind}.png'))
        ET.SubElement(assets,'material',name='v7_'+kind,texture='v7_'+kind,texuniform='true',texrepeat=f'{1/r["meters_per_tile"]} {1/r["meters_per_tile"]}',specular=str(.32 if kind=='metal' else .08),shininess=str(.25 if kind=='metal' else .04))
    def material(kind):
        r=records[kind]
        return dict(basecolor=f'v7_{kind}.png',normal=f'v7_{kind}_normal.png',arm=f'v7_{kind}_arm.png',meters_per_tile=r['meters_per_tile'],metallic=r['metallic'])
    for surface in params['surfaces']:
        kind='floor' if surface['name']=='floor' else 'cloth' if 'curtain' in surface['name'] else None
        if kind is None: continue
        surface['texture']='v7_'+kind;surface['pbr']=material(kind)
        corners=np.array(surface['corners']);repeat=np.array([np.linalg.norm(corners[1]-corners[0]),np.linalg.norm(corners[3]-corners[0])])/records[kind]['meters_per_tile']
        path=env/('env_'+surface['name']+'.obj');lines=[]
        for line in (source/'environment'/path.name).read_text().splitlines():
            if line.startswith('vt '):line='vt '+' '.join(map(str,np.array([float(x) for x in line.split()[1:]])*repeat))
            lines.append(line)
        path.write_text('\n'.join(lines)+'\n')
        tex=assets.find("texture[@name='env_"+surface['name']+"']");tex.set('file',str(env/f'v7_{kind}.png'))
    for geom in xml.iter('geom'):
        name=geom.get('name','');kind=None
        if name.startswith('v6_room_'):kind='wall'
        elif 'door_panel' in name or 'paddle_handle' in name:kind='wood'
        elif any(x in name for x in ['mast','shelf','caster_fork','caster_axle','ceiling_run','cable_tray','tray_rung','door_handle']):kind='metal'
        elif any(x in name for x in ['sling','cloth_seam']):kind='cloth'
        if kind:
            geom.set('material','v7_'+kind)
            # Do not multiply a texture by the previous flat tint a second time.
            geom.set('rgba','1 1 1 '+geom.get('rgba','1 1 1 1').split()[-1])
            params['material_geometries'][name]=material(kind)
    tree.write(folder/'scene.xml',encoding='unicode')
    (env/'parameters.json').write_text(json.dumps(params,indent=2))
    before=mujoco.MjModel.from_xml_path(str(source/'scene.xml'));after=mujoco.MjModel.from_xml_path(str(folder/'scene.xml'))
    # Texture upload may recenter meshes identically. Physical and kinematic arrays must match.
    for key in ['geom_type','geom_size','geom_pos','geom_quat','geom_contype','geom_conaffinity','body_pos','body_quat','jnt_range']:
        assert np.array_equal(getattr(before,key),getattr(after,key)),key
    hashes={}
    for name in ['g1_motion.npz','object_motion.npz','human_parameters.npz']:
        hashes[name]=hashlib.sha256((folder/name).read_bytes()).hexdigest()
        assert hashes[name]==hashlib.sha256((source/name).read_bytes()).hexdigest()
    (folder/'texture_revision.json').write_text(json.dumps(dict(complete=True,geometry_identical_v6=True,motion_hashes=hashes,textured_primitives=len(params['material_geometries']),material_library='../material_provenance.json',limitations=['Matched CC0 materials; not measured BRDFs','MuJoCo preview does not render normal/ARM maps; Viser uses PBR maps','V6 collision findings remain applicable','Sim-to-real performance unvalidated']),indent=2))
    print('TEXTURED',clip,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--clip',type=int,required=True);a=p.parse_args()
    OUT.mkdir(exist_ok=True);shutil.copy2(ROOT/'demo_reconstruction_v6/shared_scene.json',OUT/'shared_scene.json')
    build(a.clip,library())
