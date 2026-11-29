"""Serial, resumable v4 candidate generation with explicit failure receipts."""
import fcntl,json,os,subprocess,time
from pathlib import Path
R=Path.home()/'kevin';OUT=R/'eval_videos/demo_reconstruction_v4';CODE=Path(__file__).parent

def main():
 owner=os.getpid();gpu=int(os.environ.get('DEMO_GPU','6'));registry=R/'dline/gpu_slots.json'
 with (R/'dline/gpu_slots.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);entries=json.loads(registry.read_text())
  assert not any(e['gpu']==gpu and Path('/proc',str(e['owner'])).exists() for e in entries)
  registry.write_text(json.dumps(entries+[dict(owner=owner,gpu=gpu,mb=1500,study='demo_scene_v4')]))
 state=dict(pid=owner,complete=False,clips=[],started=time.time())
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
 try:
  for clip in [3,1,2,4,5,6]:
   state['active_clip']=clip;f=OUT/f'clip{clip:02d}'
   scripts=[] if (f/'collision_audit.json').exists() else ['refine_demo_scene_v4.py']
   if not scripts and not json.loads((f/'collision_audit.json').read_text()).get('collision_detection_enabled',False):scripts=['refine_demo_scene_v4.py']
   scripts+=['render_demo_reconstruction.py','render_demo_novel_views.py']
   for script in scripts:
    state['stage']=script;(OUT/'environment_controller.json').write_text(json.dumps(state,indent=2))
    cmd=[str(R/'envs/demo_gvhmr/bin/python'),'-u',str(CODE/script),'--clip',str(clip)]
    if script=='render_demo_reconstruction.py':cmd+=['--output-root',str(OUT)]
    if script=='refine_demo_scene_v4.py' and (f/'collision_audit.json').exists():cmd+=['--include-object-world']
    with (OUT/f'clip{clip:02d}.log').open('a') as log:subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
   state['clips'].append(clip)
  state['complete']=True
 except Exception as e:state['error']=str(e);raise
 finally:
  state['finished']=time.time();(OUT/'environment_controller.json').write_text(json.dumps(state,indent=2))
  with (R/'dline/gpu_slots.lock').open('a+') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX);registry.write_text(json.dumps([e for e in json.loads(registry.read_text()) if e['owner']!=owner]))
if __name__=='__main__':main()
