"""Retarget completed extractor clips with bounded CPU concurrency and receipts."""
import concurrent.futures,fcntl,json,os,subprocess,time
from pathlib import Path
root=Path.home()/'kevin';repo=root/'wt/demo-reconstruction';study=root/'eval_videos/motion_extraction_20261217'
lock=(study/'full_holosoma_chain.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
state_path=study/'full_holosoma_chain.json';states={};futures={};started=time.time()
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',XLA_PYTHON_CLIENT_PREALLOCATE='false');env.pop('HS_SPHEREHAND',None)
def save():
 temp=state_path.with_suffix('.tmp');temp.write_text(json.dumps({'pid':os.getpid(),'updated':time.time(),'clips':states},indent=2));temp.replace(state_path)
def run(method,name):
 dest=study/f'holosoma_{method}';(dest/'logs').mkdir(parents=True,exist_ok=True);(dest/'motions').mkdir(exist_ok=True)
 with (dest/f'logs/{name}.log').open('a') as log:
  if not (dest/f'inputs/{name}.npz').exists():
   py=root/('envs/motion_sam3d_body/bin/python' if method=='sam3d' else 'envs/motion_josh/bin/python')
   subprocess.run([str(py),str(repo/'cluster/prepare_full_holosoma.py'),method,name],stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
  if not (dest/f'motions/{name}.npz').exists():
   subprocess.run([str(Path.home()/'.holosoma_deps/miniconda3/envs/hsretargeting/bin/python'),'-u','examples/robot_retarget.py','--task-type','robot_only','--data-format','smplx','--task-name',name,'--data-path',str(dest/'inputs'),'--save-dir',str(dest/'motions')],cwd=root/'holosoma/src/holosoma_retargeting/holosoma_retargeting',stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
 return str(dest/f'motions/{name}.npz')
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 while time.time()-started<7200:
  for method in ['sam3d','josh']:
   for i in range(1,7):
    name=f'clip{i:02d}';key=f'{method}/{name}'
    if key not in states and (study/f'{method}_full/{name}/numeric_validation.json').exists():
     states[key]={'state':'queued','time':time.time()};futures[pool.submit(run,method,name)]=key;print('RETARGET_QUEUED',key,flush=True)
  for future,key in list(futures.items()):
   if future.done():
    try:states[key]={'state':'complete','motion':future.result(),'time':time.time()}
    except Exception as e:states[key]={'state':'failed','error':repr(e),'time':time.time()}
    del futures[future];print('RETARGET_RESULT',key,states[key],flush=True)
  save()
  if len(states)==12 and not futures:break
  time.sleep(10)
assert len(states)==12 and all(s['state']=='complete' for s in states.values()),states
