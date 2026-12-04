"""Find a geometric three-finger enclosure around a crate rim cross-section."""
from pathlib import Path
import itertools,copy,json,xml.etree.ElementTree as E
import numpy as np,mujoco
from fit_demo_dreamcontrol_hands import kin,write
from scipy.spatial import ConvexHull
from scipy.optimize import differential_evolution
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
# Use geometry directly: mesh/box surface samples against the rail box, plus
# rail-volume samples against each hand convex solid. Do not rank zero values
# returned by the geomDistance API as contact evidence.
cache={}
for g in range(m.ngeom):
 if not m.geom_contype[g] or g in objectgeoms:continue
 if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
  mesh=m.geom_dataid[g];a=m.mesh_vertadr[mesh];v=m.mesh_vert[a:a+m.mesh_vertnum[mesh]].copy();h=ConvexHull(v);surface=np.concatenate([v,v[h.simplices].mean(1)]);planes=h.equations
 elif m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX:
  v=np.array(list(itertools.product(*[[-z,z] for z in m.geom_size[g]])));h=ConvexHull(v);surface=np.concatenate([v,v[h.simplices].mean(1)]);planes=h.equations
 else:raise ValueError('Unsupported hand solid')
 cache[g]=(surface,planes)
rail_samples=np.array(list(itertools.product(np.linspace(-.008,.008,3),np.linspace(-.009,.009,3),np.linspace(-.137,.137,41))))
best=None
def score(x):
 global best
 px,py,curl,thumb=x;d.qpos[:7]=[0,0,0,1,0,0,0];d.mocap_pos[0]=[px,py,0];d.mocap_quat[0]=[1,0,0,0]
 for j in range(1,m.njnt):
  name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j);angle=0 if 'thumb_0' in name else -np.pi/3*thumb if 'thumb_1' in name else -np.pi/2*thumb if 'thumb_2' in name else np.pi/2*curl;d.qpos[m.jnt_qposadr[j]]=angle
 kin(m,d);gaps={n:1. for n in groups};depth=0.
 points=rail_samples+d.mocap_pos[0]
 for g,(surface,planes) in cache.items():
  R=d.geom_xmat[g].reshape(3,3);world=surface@R.T+d.geom_xpos[g];z=np.abs(world-d.mocap_pos[0])-[.008,.009,.137];dist=np.linalg.norm(np.maximum(z,0),axis=1)+np.minimum(z.max(1),0)
  inside=((points-d.geom_xpos[g])@R)@planes[:,:3].T+planes[:,3];depth=max(depth,-float(dist.min()),-float(inside.max(1).min()))
  for name,ids in groups.items():
   if g in ids:gaps[name]=min(gaps[name],float(np.abs(dist).min()))
 depth=max(depth,max([-float(c.dist) for c in d.contact],default=0.))
 value=max(gaps.values())+sum(gaps.values())*.2+max(0.,depth+.0002)*100
 if best is None or value<best['score']:
  best=dict(score=value,object_center_in_wrist=[px,py,0],finger_qpos=d.qpos[7:].tolist(),digit_gaps_m=gaps,max_penetration_m=max(0.,depth),curl=float(curl),thumb=float(thumb),object_quaternion_in_wrist=[1,0,0,0]);print(json.dumps(best),flush=True)
 return value
result=differential_evolution(score,[(.10,.20),(.015,.11),(.2,1.),(.2,1.)],seed=12,popsize=8,maxiter=45,tol=.002,polish=False,workers=1)
out=B/'demo_dreamcontrol_grasp_geometry2';out.mkdir(exist_ok=True);E.ElementTree(root).write(out/'canonical_rail_hand_scene.xml',encoding='unicode');write(out/'rail_enclosure_axisz.json',dict(best=best,force_closure_validated=False,scope='Direct sampled solid and surface geometry; no dynamics certificate'));print('RAIL_FIT_COMPLETE',flush=True)
