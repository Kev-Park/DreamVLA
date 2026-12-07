"""Render source-aligned parametric human playback, including audited subframes."""
import argparse,json,os,sys,subprocess,copy
from pathlib import Path
import xml.etree.ElementTree as E
os.environ.setdefault('MUJOCO_GL','egl')
import numpy as np,torch,mujoco,cv2
from scipy.spatial.transform import Rotation,Slerp
from demo_human_surface import load_surface
p=argparse.ArgumentParser();p.add_argument('playback',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
playback=a.playback.resolve();out=a.destination.resolve();out.mkdir(parents=True,exist_ok=False)
receipt=json.loads((playback/'playback_progress.json').read_text());audit=json.loads((playback/'merged_playback_audit.json').read_text())
if not audit['full_frame_coverage'] or not audit['self_ccd_pass'] or not audit['sampled_scene_audits_pass']:raise ValueError('Missing full playback audits')
src=Path(receipt['source']);sequence=np.load(receipt['sequence']);h=np.load(src/'human_parameters.npz');objects=np.load(src/'object_motion.npz');meta=json.loads((src/'retarget_receipt.json').read_text())
torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
human=load_surface(SmplxLite().eval(),src);base=[]
for i in range(0,len(h['incam_body_pose']),8):
 if 'incam_other_pose' in h:human.other_default_pose=torch.tensor(h['incam_other_pose'][i:i+8])
 with torch.no_grad():base.append(human(**{k:torch.tensor(h['incam_'+k][i:i+8]) for k in ['body_pose','betas','global_orient','transl']}).numpy())
base=np.concatenate(base);R=np.array(meta['camera_to_robotworld_rotation']);scale=meta['human_to_robot_scale'];origin=np.array(meta['camera_position'])
tree=E.parse(src/'scene.xml');template=tree.getroot();world=template.find('worldbody')
for child in list(world):
 if child.tag=='body' and child.get('name')=='pelvis':world.remove(child)
for tag in ['contact','actuator','sensor','keyframe','equality']:
 for child in template.findall(tag):template.remove(child)
quat=Rotation.from_matrix(R@np.diag([1,-1,-1])).as_quat()[[3,0,1,2]]
E.SubElement(world,'camera',name='source_camera',pos=' '.join(map(str,origin)),quat=' '.join(map(str,quat)),fovy=str(np.degrees(2*np.arctan(960/(2*np.array(meta['camera_intrinsics'])[1,1])))))
body=E.SubElement(world,'body',name='human_skin_review');E.SubElement(body,'geom',type='mesh',mesh='human_skin_review',rgba='.65 .58 .51 1',contype='0',conaffinity='0')
mesh=E.SubElement(template.find('asset'),'mesh',name='human_skin_review',face=' '.join(map(str,human.faces.ravel())))
cap=cv2.VideoCapture(str(Path.home()/'kevin/incoming/demo_vid'/(src.name+'.mov')));assert cap.isOpened()
writer=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1830x480','-r','60','-i','-','-an','-c:v','libx264','-crf','18','-preset','fast','-threads','1',str(out/'human_source_orbit.mp4')],stdin=subprocess.PIPE)
tiles=[];page=0;source_image=None;count=0
try:
 for f in range(len(base)):
  ok,img=cap.read()
  if not ok:raise RuntimeError('Source video ended early')
  source_image=cv2.cvtColor(cv2.resize(img,(610,480)),cv2.COLOR_BGR2RGB)
  for fraction in ([0.,.5] if f<len(base)-1 else [0.]):
   nxt=min(f+1,len(base)-1);path=playback/f'transition_{nxt:04d}.npz'
   if fraction and path.exists():
    z=np.load(path);k=int(np.searchsorted(z['fractions'],fraction)-1);w=(fraction-z['fractions'][k])/(z['fractions'][k+1]-z['fractions'][k]);offset=(1-w)*z['offsets'][k]+w*z['offsets'][k+1]
   else:offset=(1-fraction)*sequence['offsets'][f]+fraction*sequence['offsets'][nxt]
   vertices=((1-fraction)*base[f]+fraction*base[nxt]+offset)@R.T*scale+origin
   mesh.set('vertex',' '.join(map(str,vertices.ravel())))
   model=mujoco.MjModel.from_xml_string(E.tostring(template,encoding='unicode'));model.vis.global_.offwidth=610;model.vis.global_.offheight=480;data=mujoco.MjData(model)
   data.mocap_pos[0]=(1-fraction)*objects['position'][f]+fraction*objects['position'][nxt]
   data.mocap_quat[0]=objects['quaternion_wxyz'][f] if not fraction else Slerp([0,1],Rotation.from_quat(objects['quaternion_wxyz'][[f,nxt]][:,[1,2,3,0]]))([fraction]).as_quat()[0,[3,0,1,2]]
   mujoco.mj_forward(model,data);renderer=mujoco.Renderer(model,height=480,width=610)
   try:
    renderer.update_scene(data,camera='source_camera');front=renderer.render().copy()
    camera=mujoco.MjvCamera();camera.lookat[:]=vertices.mean(0);camera.lookat[2]=.6;camera.distance=2.2;camera.azimuth=45;camera.elevation=-15
    renderer.update_scene(data,camera=camera);orbit=renderer.render().copy()
   finally:renderer.close()
   panels=[source_image.copy(),front,orbit]
   for image,label in zip(panels,['Source video','Human source camera','Human alternate camera']):cv2.putText(image,f'{label}, frame {f+fraction:.1f}',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
   joined=np.concatenate(panels,axis=1);writer.stdin.write(joined.tobytes());count+=1
   if not fraction and (f%6==0 or f==len(base)-1):
    tiles.append(cv2.resize(joined,(1220,320)))
    if len(tiles)==4 or f==len(base)-1:
     cv2.imwrite(str(out/f'review_{page:03d}.jpg'),cv2.cvtColor(np.concatenate(tiles),cv2.COLOR_RGB2BGR));tiles=[];page+=1
   if count%20==0:print('HUMAN_RENDER',count,flush=True)
 writer.stdin.close()
 if writer.wait()!=0:raise RuntimeError('Video encoder failed')
finally:
 cap.release()
 if writer.poll() is None:writer.stdin.close();writer.wait()
(out/'render_receipt.json').write_text(json.dumps(dict(complete=True,frames=count,fps=60,source=str(src),playback=str(playback),scope='Parametric SMPL-X with audited surface offsets; full source and alternate-camera visual review',viewer_promoted=False),indent=2));print('HUMAN_PLAYBACK_RENDER_COMPLETE',flush=True)
