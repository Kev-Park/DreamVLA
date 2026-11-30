"""Serial v6 assembly and rendering with explicit failure state."""
import json,os,subprocess,time
from pathlib import Path
R=Path.home()/'kevin';OUT=R/'eval_videos/demo_reconstruction_v6';CODE=Path(__file__).parent
def main():
 OUT.mkdir(exist_ok=True);owner=os.getpid()
 state=dict(pid=owner,complete=False,clips=[],started=time.time(),renderer='OSMesa CPU');env=dict(os.environ,CUDA_VISIBLE_DEVICES='',MUJOCO_GL='osmesa',LP_NUM_THREADS='2',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
 try:
  for clip in range(1,7):
   state['active_clip']=clip
   for script in ['build_demo_room_v6.py','render_demo_reconstruction.py','render_demo_room_v6.py']:
    state['stage']=script;(OUT/'environment_controller.json').write_text(json.dumps(state,indent=2))
    cmd=[str(R/'envs/demo_gvhmr/bin/python'),'-u',str(CODE/script),'--clip',str(clip)]
    if script=='render_demo_reconstruction.py':cmd+=['--output-root',str(OUT)]
    with (OUT/f'clip{clip:02d}.log').open('a') as log:subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
   state['clips'].append(clip)
  state['complete']=True
 except Exception as e:state['error']=str(e);raise
 finally:
  state['finished']=time.time();(OUT/'environment_controller.json').write_text(json.dumps(state,indent=2))
if __name__=='__main__':main()
