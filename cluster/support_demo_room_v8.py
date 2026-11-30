"""Source-anchored static supports for v7 background assets; preserve actor motion."""
import argparse,copy,hashlib,json,shutil
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco,numpy as np
from scipy.spatial.transform import Rotation

BASE=Path.home()/'kevin/eval_videos';OUT=BASE/'demo_reconstruction_v8'
def text(v):return ' '.join(map(str,v))

def corrected_graph():
 g=json.loads((BASE/'demo_reconstruction_v7/shared_scene.json').read_text())
 # Independent generic shelving was unrelated to the source-derived objects.
 removed=[p['name'] for p in g['parts'] if p['assembly']=='rear_storage']
 g['parts']=[p for p in g['parts'] if p['assembly']!='rear_storage']
 parts={p['name']:p for p in g['parts']};added=[];checks=[];floor=-.005
 basis=np.array(g['room_basis']);q=Rotation.from_matrix(basis).as_quat()[[3,0,1,2]].tolist()
 def box(name,pos,size,color,parent):
  d=dict(name=name,type='box',pos=list(pos),size=list(size),quat=q,rgba=color,assembly='background_supports',support_parent=parent)
  added.append(d);return d
 def rod(name,a,b,parent,r=.008):
  if np.linalg.norm(np.array(a)-b)<1e-6:return
  added.append(dict(name=name,type='capsule',fromto=[*a,*b],size=[r],rgba=[.22,.23,.23,1],assembly='background_supports',support_parent=parent))
 dark=[.065,.07,.07,1]
 for name in ['detail_rear_cabinet','detail_rear_storage_crate']:
  obj=parts[name];old=copy.deepcopy(obj);obj['quat']=q
  # Original landmarks were placed on the curtain plane. Move storage behind
  # it along its camera ray, scaling dimensions to preserve projected size.
  camera=np.array(g['camera']['position']);origin=np.array(g['room_origin'])
  original_center=np.array(obj['pos']);half=np.array(obj['size'])
  cy=((camera-origin)@basis)[1];oy=((original_center-origin)@basis)[1]
  depth_scale=(cy+.055)/(cy-oy-half[1])
  assert depth_scale>=1
  center=camera+depth_scale*(original_center-camera);half*=depth_scale
  obj['pos']=center.tolist();obj['size']=half.tolist();bottom=center[2]-half[2]
  support=name+'_support';top=box(support,center-[0,0,half[2]+.012],[half[0]+.025,half[1]+.025,.012],dark,'floor')
  obj['support_parent']=support
  if name=='detail_rear_cabinet':
   bodytop=bottom-.024;box(name+'_cabinet_body',[*center[:2],(bodytop+floor)/2],[half[0]+.02,half[1]+.02,(bodytop-floor)/2],dark,'floor')
   top['support_parent']=name+'_cabinet_body'
  else:
   for i,sx in enumerate([-1,1]):
    for j,sy in enumerate([-1,1]):
     foot=center+basis@np.array([sx*(half[0]+.012),sy*(half[1]+.012),0])
     ztop=bottom-.024
     box(name+f'_leg_{i}_{j}',[*foot[:2],(floor+ztop)/2],[.012,.012,(ztop-floor)/2],dark,'floor')
   top['support_parent']=name+'_leg_0_0'
  ray_before=original_center-camera;ray_after=center-camera
  assert np.linalg.norm(np.cross(ray_before,ray_after))<1e-8
  assert ((center-origin)@basis)[1]+half[1]+.025<-.02
  checks.append(dict(object=name,kind='gravity_support',base_z=bottom,support_top_z=top['pos'][2]+top['size'][2],gap_m=bottom-top['pos'][2]-top['size'][2],image_center_preserved=True,depth_scale=float(depth_scale),curtain_clearance_m=float(-(((center-origin)@basis)[1]+half[1]+.025)),old_quat=old.get('quat'),new_quat=q,source_match='Moved behind curtain along original camera ray with matching size scaling; image center preserved. Gravity-aligned orientation and hidden cabinet/rack inferred.'))
 # Each disconnected overhead assembly gets a physical ceiling hanger.
 ceiling=g['room_bounds'][5]
 for name,obj in list(parts.items()):
  if obj['assembly'] not in ['wall_and_ceiling_fixtures','ceiling_structure']:continue
  if 'rear_' in name or 'camera_lens' in name or 'light_diffuser' in name or 'tray_rung' in name:continue
  if 'pos' in obj:
   starts=[np.array(obj['pos'])+np.array([0,0,obj['size'][2]])]
  elif 'fromto' in obj:starts=list(np.array(obj['fromto']).reshape(2,3))
  else:continue
  for j,a in enumerate(starts):
   b=a.copy();b[2]=ceiling
   assert a[2]<ceiling,(name,a,ceiling)
   rod('hanger_'+name+f'_{j}',a,b,'room_ceiling')
  obj['support_parent']='hanger_'+name+'_0'
  checks.append(dict(object=name,kind='ceiling_mount',gap_m=0.,inferred=True))
 # Attach the lenses to their observed camera housings.
 for i in range(2):
  lens=parts[f'detail_camera_lens_{i}'];housing=parts[f'detail_ceiling_camera_{i}']
  rod(f'camera_neck_{i}',housing['pos'],lens['fromto'][:3],housing['name'],.012)
  lens['support_parent']=f'camera_neck_{i}'
 g['parts']+=added
 g['inventory']=[x for x in g['inventory'] if x['name']!='rear_storage']
 g['inventory'].append(dict(name='background_supports',evidence='inferred',source_region_clip01=[100,40,800,220],notes='Cabinet/rack fitted under observed box/crate; ceiling hangers connect observed overhead fixtures. Original generic racks removed from this revision.'))
 g['support_revision']=dict(removed_unanchored_inferred_parts=removed,checks=checks,scope='Static structural connectivity and gravity-aligned storage only; not a dynamics or full-scene collision certificate')
 return g

def build(clip):
 OUT.mkdir(exist_ok=True);g=corrected_graph();(OUT/'shared_scene.json').write_text(json.dumps(g,indent=2))
 source=BASE/f'demo_reconstruction_v7/clip{clip:02d}';folder=OUT/source.name
 if not folder.exists():shutil.copytree(source,folder,ignore=shutil.ignore_patterns('*.mp4','preview_*.png','room_*.png','room_views*','transfer_verified.json'))
 tree=ET.parse(source/'scene.xml');xml=tree.getroot();world=xml.find('worldbody');params=json.loads((source/'environment/parameters.json').read_text())
 for e in xml.iter():
  if e.get('file'):e.set('file',e.get('file').replace(str(source),str(folder)))
 tr=params['shared_scene'];s=tr['scale'];rot=np.array(tr['rotation']);t=np.array(tr['translation'])
 def point(p):return np.asarray(p)@rot.T*s+t
 old=json.loads((BASE/'demo_reconstruction_v7/shared_scene.json').read_text());oldparts={p['name']:p for p in old['parts']};newparts={p['name']:p for p in g['parts']}
 changed={n for n in newparts if newparts[n]!=oldparts.get(n)};removed=set(oldparts)-set(newparts)
 previous={e.get('name'):dict(e.attrib) for e in world.findall('geom')}
 for e in list(world):
  if e.tag=='geom' and e.get('name','').removeprefix('v6_') in changed|removed:world.remove(e)
 for name in changed:
  d=copy.deepcopy(newparts[name]);d.pop('assembly');d.pop('support_parent',None);d['name']='v6_'+name
  if 'pos' in d:d['pos']=point(d['pos']).tolist()
  if 'fromto' in d:d['fromto']=point(np.array(d['fromto']).reshape(2,3)).ravel().tolist()
  else:
   r=Rotation.from_quat(np.array(d.get('quat',[1,0,0,0]))[[1,2,3,0]]).as_matrix();d['quat']=Rotation.from_matrix(rot@r).as_quat()[[3,0,1,2]].tolist()
  d['size']=(np.array(d['size'])*s).tolist();d['group']='2'
  prior=previous.get(d['name'],{})
  if 'material' in prior:d['material']=prior['material'];d['rgba']=[float(x) for x in prior.get('rgba','1 1 1 1').split()]
  if name.startswith(('hanger_','camera_neck_')):d['material']='v7_metal';d['rgba']=[1,1,1,1];params['material_geometries'][d['name']]=copy.deepcopy(next(v for v in params['material_geometries'].values() if v['basecolor']=='v7_metal.png'))
  ET.SubElement(world,'geom',**{k:text(v) if isinstance(v,list) else str(v) for k,v in d.items()})
 for n in removed:params['material_geometries'].pop('v6_'+n,None)
 params['inventory']=g['inventory'];(folder/'environment/parameters.json').write_text(json.dumps(params,indent=2));(folder/'scene_inventory.json').write_text(json.dumps(g['inventory'],indent=2))
 tree.write(folder/'scene.xml',encoding='unicode');m=mujoco.MjModel.from_xml_path(str(folder/'scene.xml'));assert m.nq==36
 appearance=json.loads((folder/'texture_revision.json').read_text());appearance['geometry_identical_v6']=False;appearance['geometry_superseded_by']='v8 support reconstruction; see support_audit.json';(folder/'texture_revision.json').write_text(json.dumps(appearance,indent=2))
 (folder/'environment_completion.json').write_text(json.dumps(dict(complete=True,revision=8,geometries=m.ngeom,source=7,physical_support_audit='compiled_support_checks.json',collision_diagnostics='../collision_review',review_required=True),indent=2))
 for file in ['g1_motion.npz','human_parameters.npz','object_motion.npz']:
  assert hashlib.sha256((folder/file).read_bytes()).digest()==hashlib.sha256((source/file).read_bytes()).digest()
 checks=g['support_revision']['checks'];assert all(abs(c['gap_m'])<1e-8 for c in checks)
 (folder/'support_audit.json').write_text(json.dumps(dict(complete=True,checks=checks,added_parts=sum(p['assembly']=='background_supports' for p in g['parts']),removed_parts=len(removed),motion_unchanged=True,collision_reaudit_required=True,scope=g['support_revision']['scope']),indent=2))
 print('SUPPORTED',clip,'added',sum(p['assembly']=='background_supports' for p in g['parts']),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--clip',required=True,type=int);a=p.parse_args();build(a.clip)
