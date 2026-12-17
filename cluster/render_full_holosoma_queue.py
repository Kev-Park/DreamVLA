"""Render completed raw retargets on a single reviewed GPU; no trajectory changes."""
import fcntl,json,os,subprocess,time
from pathlib import Path
root=Path.home()/'kevin';repo=root/'wt/demo-reconstruction';study=root/'eval_videos/motion_extraction_20261217'
lock=(study/'full_holosoma_render.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
state_path=study/'full_holosoma_render.json';states={};started=time.time()
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',XLA_PYTHON_CLIENT_PREALLOCATE='false',CUDA_VISIBLE_DEVICES='0',MUJOCO_EGL_DEVICE_ID='0',EGL_DEVICE_ID='0',MUJOCO_GL='egl')
while time.time()-started<7200:
 chain=study/'full_holosoma_chain.json'
 source=json.loads(chain.read_text())['clips'] if chain.exists() else {}
 for key,info in source.items():
  if info['state']!='complete' or key in states:continue
  method,name=key.split('/');dest=study/f'holosoma_{method}/review/{name}'
  gpu=subprocess.check_output(['python3',str(repo/'cluster/gpu_slots.py'),'reserve','--owner',str(os.getpid()),'--count','1','--mb','4000','--gpu','0'],text=True).strip()
  if gpu!='0':raise RuntimeError('Reviewed render GPU unavailable; no alternative silently allocated')
  try:
   with (dest/'render.log').open('a') as log:
    subprocess.run([str(root/'envs/demo_gvhmr/bin/python'),'-u',str(repo/'cluster/render_holosoma_comparison.py'),name,method],stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
   states[key]={'state':'complete','time':time.time()}
  except Exception as e:states[key]={'state':'failed','error':repr(e),'time':time.time()}
  finally:subprocess.run(['python3',str(repo/'cluster/gpu_slots.py'),'release','--owner',str(os.getpid()),'--gpu','0'],check=True)
  state_path.write_text(json.dumps({'pid':os.getpid(),'clips':states},indent=2));print('RENDER_RESULT',key,states[key],flush=True)
 if len(states)==12:break
 time.sleep(10)
assert len(states)==12 and all(s['state']=='complete' for s in states.values()),states
