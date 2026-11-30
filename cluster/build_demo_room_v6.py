"""Shared parametric room completion; observed evidence is separate from inference.

All six clips instantiate one canonical scene through a table-based similarity
transform. This is a procedural completion, not measured or learned hidden truth.
"""
import argparse,copy,hashlib,json,shutil
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from reconstruct_demo_environment import grid_surface,text,read_frame

ROOT=Path.home()/'kevin';BASE=ROOT/'eval_videos';OUT=BASE/'demo_reconstruction_v6'


def canonical():
 f=BASE/'demo_reconstruction_v5/clip01'
 p=json.loads((f/'environment/parameters.json').read_text());scene=json.loads((f/'scene_parameters.json').read_text())
 cam=p['camera'];K=np.array(cam['K']);R=np.array(cam['R_camera_to_world']);C=np.array(cam['position'])
 curtain=next(s for s in p['surfaces'] if s['name']=='curtains');cs=np.array(curtain['corners'])
 origin=(cs[0]+cs[1])/2;origin[2]=0
 x=cs[1]-cs[0];x[2]=0;x/=np.linalg.norm(x);y=np.cross([0,0,1],x)
 if np.dot(y,C-origin)<0:y=-y;x=-x
 basis=np.stack([x,y,[0,0,1]],axis=1)
 scale=p['background_robot']['scale'];height=3.3*scale
 c_local=(C-origin)@basis
 halfwidth=max(3.1*scale,abs(c_local[0])+1.2);front=max(4.6*scale,c_local[1]+1.4)
 bounds=[-halfwidth,halfwidth,-1.2*scale,front,0,height]
 parts=[];inventory=[];surfaces=[]
 def assembly(name,evidence,region=None,notes=''):
  inventory.append(dict(name=name,evidence=evidence,source_region_clip01=region,notes=notes))
  return name
 def add(group,name,kind,**kw):parts.append(dict(assembly=group,name=name,type=kind,**kw))
 def box(group,name,center,size,color,quat=None):
  add(group,name,'box',pos=np.asarray(center).tolist(),size=(np.asarray(size)/2).tolist(),rgba=color,**({'quat':list(quat)} if quat is not None else {}))
 def beam(group,name,a,b,r,color):add(group,name,'capsule',fromto=[*a,*b],size=[r],rgba=color)
 def at(a):return origin+basis@np.array(a)
 roomquat=Rotation.from_matrix(basis).as_quat()[[3,0,1,2]]
 dark=[.055,.06,.065,1];steel=[.32,.34,.35,1];white=[.72,.71,.66,1]
 g=assembly('room_envelope','inferred',None,'Closed room beyond the recorded field of view; dimensions are plausible estimates, not recovered measurements.')
 for name,pos,size in [('back',[0,bounds[2]-.06,height/2],[2*halfwidth,.12,height]),('front',[0,front+.06,height/2],[2*halfwidth,.12,height]),('left',[-halfwidth-.06,(front+bounds[2])/2,height/2],[.12,front-bounds[2],height]),('right',[halfwidth+.06,(front+bounds[2])/2,height/2],[.12,front-bounds[2],height]),('ceiling',[0,(front+bounds[2])/2,height+.04],[2*halfwidth,front-bounds[2],.08])]:
  box(g,'room_'+name,at(pos),size,white,roomquat)
 floor=[at([a,b,-.004]).tolist() for a,b in [(-halfwidth,bounds[2]),(halfwidth,bounds[2]),(halfwidth,front),(-halfwidth,front)]]
 surfaces.append(dict(name='floor',corners=floor,ripple=0,texture='v6_floor',evidence='observed material class; inferred extent and tile pattern'))
 # Floor slab and skirting provide solid geometry from either side.
 box(g,'floor_slab',at([0,(front+bounds[2])/2,-.04]),[2*halfwidth,front-bounds[2],.07],[.20,.21,.21,1],roomquat)
 for side in [-1,1]:box(g,f'skirting_{side}',at([side*(halfwidth-.01),(front+bounds[2])/2,.04]),[.025,front-bounds[2],.08],dark,roomquat)
 assembly('floor_mats','partly_observed',[0,590,1220,960],'Full floor material generated in local UV coordinates; source-photo robot/person ghosts removed.')
 g=assembly('curtain_partition','partly_observed',[0,100,1220,650],'Front silhouette from source landmarks; backs, thickness, seams, support feet and returns inferred.')
 # Preserve the source-aligned front sheet and add a separate back surface.
 surfaces.append(dict(name='curtains',corners=cs.tolist(),ripple=.014*scale,texture='v6_curtain',evidence='observed silhouette; procedural cloth material'))
 rear=cs-y*.018
 surfaces.append(dict(name='curtain_back',corners=rear[[1,0,3,2]].tolist(),ripple=.014*scale,texture='v6_curtain',evidence='inferred backside'))
 for i,t in enumerate([0,.25,.5,.75,1]):
  low=cs[0]*(1-t)+cs[1]*t;high=cs[3]*(1-t)+cs[2]*t
  beam(g,f'curtain_post_{i}',low-y*.04,high-y*.04,.014*scale,dark)
  for sign in [-1,1]:beam(g,f'curtain_foot_{i}_{sign}',low+[0,0,.025],low+sign*y*.23*scale+[0,0,.025],.016*scale,dark)
  beam(g,f'cloth_seam_{i}',low+y*.002,high+y*.002,.003*scale,[.10,.105,.11,1])
 beam(g,'curtain_continuous_top',cs[3],cs[2],.016*scale,dark)
 # Short returned ends make the partition an object with volume, not a backdrop.
 for side in [0,1]:
  lo=cs[side];hi=cs[3-side];end=lo-y*.55*scale;endhi=hi-y*.55*scale
  surfaces.append(dict(name=f'curtain_return_{side}',corners=[lo.tolist(),end.tolist(),endhi.tolist(),hi.tolist()],ripple=.012*scale,texture='v6_curtain',evidence='inferred return behind observed partition'))
  beam(g,f'curtain_return_rail_{side}',hi,endhi,.014*scale,dark)
 # Retain the visible equipment geometry from the canonical source scene.
 source_xml=ET.parse(f/'scene.xml');world=source_xml.getroot().find('worldbody')
 assembly('hoist_and_robot_stand','partly_observed',[0,0,420,810],'Observed mast/boom/winch/rigging/rolling base; hidden side details and fasteners completed.')
 assembly('table_and_equipment','partly_observed',[490,505,1220,960],'Existing fitted table retained per clip; underside, hinges, braces, wheels and markings completed.')
 assembly('wall_and_ceiling_fixtures','partly_observed',[0,0,1220,210],'Visible conduits, suspended fixtures and storage; repeated out-of-frame fixtures inferred.')
 for e in world.findall('geom'):
  name=e.get('name','')
  if name.startswith('env_background_robot_'):continue
  if name.startswith('env_') and e.get('type') not in ['mesh','plane'] or name.startswith('detail_'):
   if any(s in name for s in ['rear_wall_completion','curtain_','table_support','hoist_vertical']):continue
   group='table_and_equipment' if any(s in name for s in ['table_','paddle_']) else 'hoist_and_robot_stand' if any(s in name for s in ['hoist','sling','suspension','support_','stand_']) else 'wall_and_ceiling_fixtures'
   d={k:([float(v) for v in val.split()] if k in ['pos','size','rgba','quat','fromto','euler'] else val) for k,val in e.attrib.items() if k in ['name','type','pos','size','rgba','quat','fromto','euler']}
   d['assembly']=group;parts.append(d)
 # Structural mast, wheeled carriage, pulley and mast adjustment holes.
 pole=np.array(next(b for b in p['boxes'] if b['name']=='hoist_vertical')['center']);mastbase=pole.copy();mastbase[2]=0
 masttop=pole.copy();masttop[2]=2.2*scale
 box('hoist_and_robot_stand','hoist_mast',pole,[.06*scale,.06*scale,2.2*scale],dark)
 for i,z in enumerate(np.linspace(.2,1.8,12)*scale):
  add('hoist_and_robot_stand',f'mast_pin_{i}','sphere',pos=(mastbase+y*.033*scale+[0,0,z]).tolist(),size=[.004*scale],rgba=[.35,.35,.34,1])
 stand=np.array(next(b for b in p['boxes'] if b['name']=='support_left_rail')['center'])+[.4*scale,0,0]
 for i,xx in enumerate([-.4,.4]):
  for j,yy in enumerate([-.4,.4]):
   center=stand+np.array([xx*scale,yy*scale,-.025*scale])
   box('hoist_and_robot_stand',f'caster_fork_{i}_{j}',center+[0,0,.025*scale],[.045*scale,.055*scale,.04*scale],steel)
   beam('hoist_and_robot_stand',f'caster_axle_{i}_{j}',center+[-.025*scale,0,0],center+[.025*scale,0,0],.009*scale,steel)
 for j,z in enumerate([.1,.9,1.8]):box('hoist_and_robot_stand',f'mast_clamp_{j}',mastbase+[0,0,z*scale],[.08*scale,.075*scale,.055*scale],steel)
 # Ground strip visible behind the parked robot: a physical thin mat.
 def ground(px):
  ray=R@np.linalg.solve(K,[*px,1.]);return C-ray*C[2]/ray[2]
 a=ground([0,670]);b=ground([430,590]);strip=(a+b)/2
 angle=np.arctan2((b-a)[1],(b-a)[0]);q=Rotation.from_euler('z',angle).as_quat()[[3,0,1,2]]
 box('floor_mats','blue_floor_strip',strip+[0,0,.002],[np.linalg.norm(b-a),.13*scale,.006],[.12,.40,.57,1],q)
 box('floor_mats','cream_floor_strip',strip-y*.15*scale+[0,0,.001],[np.linalg.norm(b-a),.25*scale,.005],[.61,.62,.55,1],q)
 # Visible storage is completed to full shelving behind the curtain.
 g=assembly('rear_storage','partly_observed',[110,45,790,215],'Visible tops guide placement. Hidden shelves and cabinet bodies inferred behind curtain.')
 for unit,xx in enumerate([-1.25*scale,.75*scale]):
  yy=-.65*scale;w=.72*scale;d=.40*scale;h=2.05*scale
  for sx in [-1,1]:
   for sy in [-1,1]:box(g,f'shelf_post_{unit}_{sx}_{sy}',at([xx+sx*w/2,yy+sy*d/2,h/2]),[.025*scale,.025*scale,h],dark,roomquat)
  for level in range(5):box(g,f'shelf_{unit}_{level}',at([xx,yy,(.15+.43*level)*scale]),[w,d,.025*scale],steel,roomquat)
  for level in [1,2,3]:box(g,f'storage_bin_{unit}_{level}',at([xx,yy,(.15+.43*level+.12)*scale]),[w*.68,d*.8,.22*scale],[.22,.25,.25,1],roomquat)
 # Ceiling structure runs across the room, with fixtures on both unseen sides.
 g=assembly('ceiling_structure','partly_observed',[0,0,1220,110],'Full tray, hangers, cable routing and light housings inferred from visible fragments.')
 for k,xx in enumerate(np.linspace(-halfwidth+.3,halfwidth-.3,4)):
  beam(g,f'ceiling_run_{k}',at([xx,bounds[2],height-.12]),at([xx,front,height-.12]),.018,steel)
  for j,yy in enumerate(np.linspace(0,front-.3,3)):
   box(g,f'light_housing_{k}_{j}',at([xx,yy,height-.19]),[.06,.70,.035],[.82,.82,.76,1],roomquat)
   box(g,f'light_diffuser_{k}_{j}',at([xx,yy,height-.212]),[.045,.66,.009],[.96,.96,.89,1],roomquat)
 for j,yy in enumerate([-.4,front*.55]):
  beam(g,f'cable_tray_left_{j}',at([-halfwidth,yy-.05,height-.08]),at([halfwidth,yy-.05,height-.08]),.008,steel)
  beam(g,f'cable_tray_right_{j}',at([-halfwidth,yy+.05,height-.08]),at([halfwidth,yy+.05,height-.08]),.008,steel)
  for k,xx in enumerate(np.arange(-halfwidth,halfwidth,.22)):
   beam(g,f'tray_rung_{j}_{k}',at([xx,yy-.05,height-.08]),at([xx,yy+.05,height-.08]),.004,steel)
 # Plausible closed room beyond camera: doorway, wall panels and service outlets.
 g=assembly('unseen_room_completion','inferred',None,'Deliberately sparse inferred surroundings, with entry door, wall services and open circulation space.')
 doorx=halfwidth-.016;doory=front-.9*scale
 box(g,'door_panel',at([doorx,doory,1.02*scale]),[.025,.82*scale,2.04*scale],[.43,.42,.37,1],roomquat)
 for sign in [-1,1]:box(g,f'door_jamb_{sign}',at([doorx-.015,doory+sign*.44*scale,1.04*scale]),[.04,.04*scale,2.08*scale],steel,roomquat)
 box(g,'door_header',at([doorx-.015,doory,2.10*scale]),[.04,.92*scale,.05*scale],steel,roomquat)
 beam(g,'door_handle',at([doorx-.04,doory+.27*scale,.96*scale]),at([doorx-.04,doory+.36*scale,.96*scale]),.012,steel)
 for side in [-1,1]:
  for j,yy in enumerate([.5,front*.65]):box(g,f'wall_socket_{side}_{j}',at([side*(halfwidth-.015),yy,.32*scale]),[.025,.07,.11],[.70,.69,.65,1],roomquat)
 assembly('background_humanoid','observed',[190,280,355,730],'G1 model with editable joint angles; exact source robot identity and pose remain approximate.')
 assembly('demonstrating_actor','motion',[430,40,680,950],'Human SMPL and articulated G1 motion preserved from v5; not baked into scene textures.')
 assembly('manipulated_object','motion',None,'Per-clip bottle/crate geometry and trajectory preserved; not part of static room.')
 return dict(canonical_clip=1,table=scene['table'],camera=cam,room_basis=basis.tolist(),room_origin=origin.tolist(),room_bounds=bounds,parts=parts,surfaces=surfaces,inventory=inventory,background_robot=p['background_robot'],method='Shared procedural completion from visible evidence; hidden geometry is inferred, not recovered ground truth',unresolved=['metric depth calibration','fine cable routing and small labels','unseen room layout cannot be verified','skin and dynamic collision validity'])


def build(clip):
 OUT.mkdir(exist_ok=True);shared=OUT/'shared_scene.json'
 if not shared.exists():shared.write_text(json.dumps(canonical(),indent=2))
 graph=json.loads(shared.read_text());source=BASE/f'demo_reconstruction_v5/clip{clip:02d}';folder=OUT/f'clip{clip:02d}'
 if not folder.exists():shutil.copytree(source,folder)
 for name in ['novel_views.png','novel_views_receipt.json','view_60.png','view_90.png','view_120.png']:
  inherited=folder/name
  if inherited.exists():
   assert hashlib.sha256(inherited.read_bytes()).digest()==hashlib.sha256((source/name).read_bytes()).digest()
   archive=folder/'inherited_v5_previews';archive.mkdir(exist_ok=True)
   inherited.replace(archive/name)
 env=folder/'environment';scene=json.loads((source/'scene_parameters.json').read_text());a=graph['table'];b=scene['table']
 s=b['height']/a['height'];rot=Rotation.from_euler('z',b['yaw_radians']-a['yaw_radians']).as_matrix();translation=np.array([*b['center_xy'],0])-s*rot@np.array([*a['center_xy'],0])
 def point(p):return (np.asarray(p)@rot.T*s+translation)
 def quat(q):return Rotation.from_matrix(rot@Rotation.from_quat(np.asarray(q)[[1,2,3,0]]).as_matrix()).as_quat()[[3,0,1,2]]
 tree=ET.parse(source/'scene.xml');xml=tree.getroot();world=xml.find('worldbody');assets=xml.find('asset')
 for e in xml.iter():
  if e.get('file'):e.set('file',e.get('file').replace(str(source),str(folder)))
 for e in list(world):
  if e.get('name','').startswith(('env_','detail_','collision_')):world.remove(e)
 for e in list(assets):
  if e.get('name','').startswith('env_'):assets.remove(e)
 contacts=xml.find('contact')
 if contacts is not None:
  for e in list(contacts):
   if e.tag=='pair':contacts.remove(e)
 params=json.loads((source/'environment/parameters.json').read_text());params['surfaces']=[]
 params['shared_scene']=dict(file='../../shared_scene.json',canonical_clip=1,scale=s,rotation=rot.tolist(),translation=translation.tolist(),alignment='Table yaw/height/center similarity; not joint multiview bundle adjustment')
 params['inventory']=graph['inventory'];params['texture_mapping']='surface_local'
 for spec in graph['parts']:
  d=copy.deepcopy(spec);d.pop('assembly');d['name']='v6_'+d['name']
  if 'pos' in d:d['pos']=point(d['pos']).tolist()
  if 'fromto' in d:d['fromto']=point(np.array(d['fromto']).reshape(2,3)).ravel().tolist()
  elif 'quat' in d:d['quat']=quat(d['quat']).tolist()
  else:d['quat']=Rotation.from_matrix(rot).as_quat()[[3,0,1,2]].tolist()
  d['size']=(np.array(d['size'])*s).tolist();d['group']='2'
  ET.SubElement(world,'geom',**{k:text(v) if isinstance(v,list) else v for k,v in d.items()})
 # Procedural intrinsic materials remove view-baked people, robot and cast shadows.
 yy,xx=np.mgrid[:1024,:1024];rng=np.random.default_rng(6)
 floor=np.clip(74+rng.normal(0,1.5,(1024,1024)),0,255).astype(np.uint8);floor[(xx%128<2)|(yy%128<2)]=49
 cloth=np.clip(35+4*np.sin(xx*.11)+rng.normal(0,.6,(1024,1024)),0,255).astype(np.uint8)
 for name,img in [('v6_floor',floor),('v6_curtain',cloth)]:cv2.imwrite(str(env/(name+'.png')),np.repeat(img[...,None],3,axis=2),[cv2.IMWRITE_PNG_COMPRESSION,0])
 surfaces=copy.deepcopy(graph['surfaces'])
 # Preserve rectified observed table-apron appearance (including visible labels)
 # on its actual surface, with inferred solid backing around all four edges.
 source_params=json.loads((source/'environment/parameters.json').read_text())
 for apron in source_params['surfaces']:
  if 'apron' in apron['name']:
   item=copy.deepcopy(apron);item['local']=True;item['evidence']='Rectified visible table apron from source video';surfaces.append(item)
 table_body=world.find("body[@name='demo_table']")
 for side in [-1,1]:
  for axis in [0,1]:
   pos=[0.,0.,b['height']-.045];pos[axis]=side*((b['length'] if axis==0 else b['width'])/2-.014)
   size=[b['length']/2,b['width']/2,.045];size[axis]=.012
   ET.SubElement(table_body,'geom',name=f'v6_table_apron_backing_{axis}_{side}',type='box',pos=text(pos),size=text(size),rgba='.035 .04 .04 1',group='2')
 # Table top: complete blue playing surface, white perimeter and centre stripe.
 t=b;rt=Rotation.from_euler('z',t['yaw_radians']).as_matrix();cs=np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]])*np.array([t['length']/2,t['width']/2,1]);cs=cs@rt.T+[*t['center_xy'],t['height']+.001]
 image=read_frame(ROOT/'incoming/demo_vid/clip01.mov');hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV);mask=(np.indices(hsv.shape[:2])[0]>510)&(np.indices(hsv.shape[:2])[1]>850)&(hsv[:,:,0]>90)&(hsv[:,:,0]<120)&(hsv[:,:,1]>40)
 color=np.median(image[mask],axis=0) if mask.sum()>100 else [145,113,77]
 atlas=np.broadcast_to(color.astype(np.uint8),(1024,1024,3)).copy();atlas[(xx<10)|(xx>1013)|(yy<16)|(yy>1007)|(abs(yy-512)<2)]=235
 cv2.imwrite(str(env/'v6_table.png'),atlas,[cv2.IMWRITE_PNG_COMPRESSION,0])
 surfaces.append(dict(name='table_appearance',corners=cs.tolist(),ripple=0,texture='v6_table',local=True,evidence='Source-sampled blue; metric playing markings completed'))
 for surface in surfaces:
  d=copy.deepcopy(surface)
  if not d.pop('local',False):d['corners']=point(d['corners']).tolist();d['ripple']*=s
  name='env_'+d['name'];mesh=grid_surface(d['corners'],d['ripple']);u,v=np.meshgrid(np.linspace(0,1,40),np.linspace(0,1,40))
  with (env/f'{name}.obj').open('w') as f:
   for vertex in mesh.vertices:f.write('v '+text(vertex)+'\n')
   for uv in np.stack([u,v],-1).reshape(-1,2):f.write('vt '+text(uv)+'\n')
   for face in mesh.faces+1:f.write('f '+' '.join(f'{i}/{i}' for i in face)+'\n')
  ET.SubElement(assets,'texture',name=name,type='2d',file=str(env/(d['texture']+'.png')))
  ET.SubElement(assets,'material',name=name,texture=name,texuniform='false')
  ET.SubElement(assets,'mesh',name=name,file=str(env/f'{name}.obj'),inertia='shell')
  ET.SubElement(world,'geom',name=name,type='mesh',mesh=name,material=name,group='2',contype='0',conaffinity='0')
  params['surfaces'].append(d)
 # Reuse the articulated background robot's visual caches with the same similarity.
 canonical_folder=BASE/'demo_reconstruction_v5/clip01';original=ET.parse(canonical_folder/'scene.xml')
 for g in original.findall('./worldbody/geom'):
  if not g.get('name','').startswith('env_background_robot_'):continue
  name=g.get('name');path=canonical_folder/'environment'/f'{name}.obj';lines=[]
  for line in path.read_text().splitlines():
   if line.startswith('v '):line='v '+text(point([float(x) for x in line.split()[1:]]))
   lines.append(line)
  (env/f'{name}.obj').write_text('\n'.join(lines)+'\n');ET.SubElement(assets,'mesh',name=name,file=str(env/f'{name}.obj'))
  world.append(copy.deepcopy(g))
 params['background_robot']=copy.deepcopy(graph['background_robot']);params['background_robot']['ground_position']=point(params['background_robot']['ground_position']).tolist();params['background_robot']['scale']*=s
 params['background_robot']['yaw']+=b['yaw_radians']-a['yaw_radians']
 (env/'parameters.json').write_text(json.dumps(params,indent=2));(folder/'scene_inventory.json').write_text(json.dumps(graph['inventory'],indent=2))
 temporary=folder/'scene_v6.tmp.xml';tree.write(temporary,encoding='unicode');m=mujoco.MjModel.from_xml_path(str(temporary));assert m.nq==36;temporary.replace(folder/'scene.xml')
 for name in ['g1_motion.npz','object_motion.npz','human_parameters.npz']:
  assert hashlib.sha256((folder/name).read_bytes()).digest()==hashlib.sha256((source/name).read_bytes()).digest()
 for name in ['collision_audit.json','human_collision_audit.json']:
  (folder/name).write_text(json.dumps(dict(passed=False,scene_changed=True,scope='v6 scene is new; no collision-free claim',requires_reaudit=True),indent=2))
 receipt=dict(complete=True,geometries=m.ngeom,assemblies=len(graph['inventory']),canonical_parts=len(graph['parts']),motion_sha256_matches_v5=True,room_closed=True,geometry_inferred=True,review_required=True)
 (folder/'environment_completion.json').write_text(json.dumps(receipt,indent=2));print('V6_READY',clip,receipt,flush=True)


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--clip',type=int,required=True);a=p.parse_args();build(a.clip)
