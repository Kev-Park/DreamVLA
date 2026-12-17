"""Render immutable numerical contact states for close-up geometry diagnosis only."""
import argparse,json,os,subprocess,sys
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('contacts',type=Path);p.add_argument('output',type=Path);p.add_argument('--states',nargs='+',required=True);p.add_argument('--gpu',type=int,required=True);a=p.parse_args()
 root=a.root.expanduser();contacts=a.contacts.expanduser();out=a.output.expanduser();out.mkdir(parents=True,exist_ok=False)
 slots=Path(__file__).resolve().parents[1]/'gpu_slots.py';owner=str(os.getpid())
 selected=subprocess.check_output([sys.executable,str(slots),'reserve','--owner',owner,'--count','1','--mb','2000','--gpu',str(a.gpu)],text=True).split();assert selected==[str(a.gpu)]
 try:
  os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu),MUJOCO_EGL_DEVICE_ID='0',MUJOCO_GL='egl')
  import cv2,numpy as np,mujoco
  cv2.setNumThreads(1)
  from .runtime import upstream
  from .native_separation import set_native_state
  from .spec import digest
  upstream()
  from anyto.robot import Robot
  robot=Robot(root/'embodiment/robot_spec.json',symmetrize=False,use_limit_overrides=False)
  h=json.loads((contacts/'contact_hypothesis.json').read_text())
  m=mujoco.MjModel.from_xml_path(str(contacts/'optimization_scene.xml'));m.vis.global_.offwidth=480;m.vis.global_.offheight=480
  d=mujoco.MjData(m);renderer=mujoco.Renderer(m,height=480,width=480);rows=[];inputs={}
  for name in a.states:
   path=root/name/'optimizer_state.npz';inputs[name]=digest(path);state=dict(np.load(path));q=state['robot'][:,0].copy();o=state['object'][:,0].copy()
   q[3:7]/=np.linalg.norm(q[3:7]);o[3:7]/=np.linalg.norm(o[3:7]);set_native_state(m,d,robot,q,o,h['registration']);mujoco.mj_forward(m,d)
   panels=[]
   for i,az in enumerate((135,45,135,225)):
    cam=mujoco.MjvCamera();cam.lookat[:]=d.xpos[m.body('demo_object').id];cam.distance=2.3 if i==0 else .65;cam.azimuth=az;cam.elevation=-15
    renderer.update_scene(d,camera=cam);im=renderer.render().copy();cv2.putText(im,f'{name} / {az}',(8,20),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1);panels.append(im)
   rows.append(np.concatenate(panels,axis=1))
  renderer.close();cv2.imwrite(str(out/'contact_states.jpg'),cv2.cvtColor(np.concatenate(rows,axis=0),cv2.COLOR_RGB2BGR))
  (out/'receipt.json').write_text(json.dumps(dict(input_sha256=inputs,accepted=False,motion_generated=False,purpose='Native collider/hand close-up diagnostic; not visual-fidelity or motion acceptance',gpu=a.gpu),indent=2));print('CONTACT_STATE_RENDER_COMPLETE',flush=True)
 finally:subprocess.run([sys.executable,str(slots),'release','--owner',owner,'--gpu',str(a.gpu)],check=True)
if __name__=='__main__':main()
