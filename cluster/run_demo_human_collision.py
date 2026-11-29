"""Run bounded human refinement jobs with persistent state and GPU reservation."""
import argparse,fcntl,json,os,subprocess,time
from pathlib import Path
R=Path.home()/'kevin';OUT=R/'eval_videos/demo_reconstruction_v4';CODE=Path(__file__).parent

def main():
 p=argparse.ArgumentParser();p.add_argument('--clips',nargs='+',type=int,default=[3,1,2,4,5,6]);p.add_argument('--gpu',type=int,default=8);a=p.parse_args()
 owner=os.getpid();gpu=a.gpu;registry=R/'dline/gpu_slots.json';state_path=OUT/f'human_controller_clip{a.clips[0]:02d}_gpu{gpu}.json'
 with (R/'dline/gpu_slots.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);entries=json.loads(registry.read_text())
  live=[e for e in entries if e['gpu']==gpu and Path('/proc',str(e['owner'])).exists()]
  assert all(e['study']=='demo_human_collision_v4' and Path('/proc',str(e['owner'])).stat().st_uid==os.getuid() for e in live)
  assert sum(e['mb'] for e in live)+6000<=40000
  registry.write_text(json.dumps(entries+[dict(owner=owner,gpu=gpu,mb=6000,study='demo_human_collision_v4')]))
 state=dict(pid=owner,complete=False,clips=[],started=time.time())
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
 try:
  for clip in a.clips:
   state['active_clip']=clip;state['stage']='human_collision';state_path.write_text(json.dumps(state,indent=2))
   robot_report=OUT/f'clip{clip:02d}/collision_audit.json'
   if not json.loads(robot_report.read_text()).get('collision_detection_enabled',False):
    state['stage']='robot_object_reaudit';state_path.write_text(json.dumps(state,indent=2))
    with (OUT/f'human_clip{clip:02d}.log').open('a') as log:subprocess.run([str(R/'envs/demo_gvhmr/bin/python'),'-u',str(CODE/'refine_demo_scene_v4.py'),'--clip',str(clip),'--include-object-world'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
   robot=json.loads(robot_report.read_text())
   if not robot.get('collision_detection_enabled') or not robot['passed']:raise RuntimeError(f'Clip {clip}: robot/object audit has unresolved penetrations')
   state['stage']='human_collision';state_path.write_text(json.dumps(state,indent=2))
   with (OUT/f'human_clip{clip:02d}.log').open('a') as log:subprocess.run([str(R/'envs/demo_gvhmr/bin/python'),'-u',str(CODE/'refine_demo_human_collisions.py'),'--clip',str(clip)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
   result=json.loads((OUT/f'clip{clip:02d}/human_collision_audit.json').read_text())
   if not result.get('collision_detection_enabled') or not result['passed']:raise RuntimeError(f'Human clip {clip}: unresolved penetrations; review before continuation')
   state['stage']='render';state_path.write_text(json.dumps(state,indent=2))
   with (OUT/f'human_clip{clip:02d}.log').open('a') as log:
    subprocess.run([str(R/'envs/demo_gvhmr/bin/python'),'-u',str(CODE/'render_demo_reconstruction.py'),'--clip',str(clip),'--output-root',str(OUT)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    subprocess.run([str(R/'envs/demo_gvhmr/bin/python'),'-u',str(CODE/'render_demo_novel_views.py'),'--clip',str(clip)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
   state['clips'].append(clip)
  state['complete']=True
 except Exception as e:state['error']=str(e);raise
 finally:
  state['finished']=time.time();state_path.write_text(json.dumps(state,indent=2))
  with (R/'dline/gpu_slots.lock').open('a+') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX);registry.write_text(json.dumps([e for e in json.loads(registry.read_text()) if e['owner']!=owner]))
if __name__=='__main__':main()
