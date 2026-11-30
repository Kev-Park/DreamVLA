"""Build and render an isolated environment revision with durable status."""
import fcntl,json,os,subprocess,time
from pathlib import Path
R=Path.home()/'kevin';OUT=R/'eval_videos/demo_reconstruction_v5';CODE=Path(__file__).parent

def main():
 OUT.mkdir(exist_ok=True);owner=os.getpid();gpu=0;registry=R/'dline/gpu_slots.json'
 with (R/'dline/gpu_slots.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);entries=json.loads(registry.read_text())
  assert not any(e['gpu']==gpu and Path('/proc',str(e['owner'])).exists() for e in entries)
  registry.write_text(json.dumps(entries+[dict(owner=owner,gpu=gpu,mb=1500,study='demo_scene_v5')]))
 state=dict(pid=owner,complete=False,clips=[],started=time.time())
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
 try:
  for clip in range(1,7):
   state['active_clip']=clip
   for script in ['populate_demo_environment.py','render_demo_reconstruction.py','render_demo_novel_views.py']:
    state['stage']=script;(OUT/'environment_controller.json').write_text(json.dumps(state,indent=2))
    cmd=[str(R/'envs/demo_gvhmr/bin/python'),'-u',str(CODE/script)]
    cmd+=['--clips' if script=='populate_demo_environment.py' else '--clip',str(clip)]
    if script!='populate_demo_environment.py':cmd+=['--output-root',str(OUT)]
    with (OUT/f'clip{clip:02d}.log').open('a') as log:subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
   state['clips'].append(clip)
  state['complete']=True
 except Exception as e:state['error']=str(e);raise
 finally:
  state['finished']=time.time();(OUT/'environment_controller.json').write_text(json.dumps(state,indent=2))
  with (R/'dline/gpu_slots.lock').open('a+') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX);registry.write_text(json.dumps([e for e in json.loads(registry.read_text()) if e['owner']!=owner]))
if __name__=='__main__':main()
