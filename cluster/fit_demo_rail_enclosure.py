"""Find a geometric three-finger enclosure around a crate rim cross-section."""
from pathlib import Path
import itertools,copy,json,xml.etree.ElementTree as E
import numpy as np,mujoco
from fit_demo_dreamcontrol_hands import kin,write
B=Path.home()/'kevin/eval_videos';src=B/'demo_reconstruction_v12_dreamcontrol_continuous/clip03';root=E.parse(src/'scene.xml').getroot();world=root.find('worldbody');hand=copy.deepcopy(next(b for b in root.iter('body') if b.get('name')=='right_wrist_yaw_link'));bottle=E.Element('body',name='demo_object',mocap='true');E.SubElement(bottle,'geom',name='crate_rim',type='box',size='.008 .009 .137',rgba='.06 .06 .06 1')
for e in list(world):world.remove(e)
for e in list(hand):
 if e.tag=='joint':hand.remove(e)
E.SubElement(hand,'freejoint',name='grasp_root');hand.set('pos','0 0 0');hand.set('quat','1 0 0 0');world.append(hand);bottle.set('pos','.175 .07 0');bottle.set('quat','1 0 0 0');world.append(bottle)
for tag in ['contact','actuator','sensor','equality','keyframe']:
 for e in root.findall(tag):root.remove(e)
m=mujoco.MjModel.from_xml_string(E.tostring(root,encoding='unicode'));m.opt.disableflags=0;d=mujoco.MjData(m);objectgeoms=[g for g in range(m.ngeom) if m.body_mocapid[m.geom_bodyid[g]]>=0];groups={n:[] for n in ['thumb','index','middle']}
for g in range(m.ngeom):
 name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[g])) or ''
 if m.geom_contype[g]:
  for n in groups:
   if '_hand_'+n in name:groups[n].append(g)
best=None;count=0;passing=0;least=None
for x,y,curl,thumb in itertools.product([.10,.12,.14,.16,.18],np.linspace(.02,.10,17),np.linspace(0,1.,11),np.linspace(0,1.,11)):
 d.mocap_pos[0]=[x,y,0]
 for j in range(1,m.njnt):
  name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j);angle=0 if 'thumb_0' in name else -np.pi/3*thumb if 'thumb_1' in name else -np.pi/2*thumb if 'thumb_2' in name else np.pi/2*curl;d.qpos[m.jnt_qposadr[j]]=angle
 kin(m,d);depth=max([-float(c.dist) for c in d.contact],default=0)
 depth=max(depth,max([-mujoco.mj_geomDistance(m,d,g,h,1.,None) for g in range(m.ngeom) if m.geom_contype[g] and g not in objectgeoms for h in objectgeoms],default=0))
 if least is None or depth<least['depth']:least=dict(depth=depth,x=x,y=y,curl=curl,thumb=thumb,pairs=[(mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,c.geom1),mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,c.geom2),float(c.dist)) for c in d.contact if c.dist<0])
 if depth>.00005:continue
 passing+=1;gaps={n:min(mujoco.mj_geomDistance(m,d,g,h,1.,None) for g in geoms for h in objectgeoms) for n,geoms in groups.items()};score=max(gaps.values())+.1*sum(gaps.values());count+=1
 if best is None or score<best['score']:
  best=dict(score=score,object_center_in_wrist=[x,y,0],finger_qpos=d.qpos[7:].tolist(),finger_joint_names=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) for j in range(1,m.njnt)],digit_gaps_m=gaps,max_penetration_m=max(0,depth),curl=float(curl),thumb=float(thumb),object_quaternion_in_wrist=d.mocap_quat[0].tolist())
print('LEAST_PENETRATION',least,flush=True)
assert best is not None
out=B/'demo_dreamcontrol_grasp';out.mkdir(exist_ok=True);E.ElementTree(root).write(out/'canonical_rail_hand_scene.xml',encoding='unicode');write(out/'rail_enclosure_axisz.json',dict(best=best,nonpenetrating_candidates=passing,force_closure_validated=False,scope='Geometric enclosure around a 16 by 18 mm rail section; actual crate and whole-body clearance require independent checks, no dynamics or friction validation'));print(json.dumps(best),flush=True)
