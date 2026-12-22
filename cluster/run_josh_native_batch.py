"""Render saved native JOSH scenes without modifying motion or reconstruction."""
import json,os,subprocess,sys,time
from pathlib import Path
root=Path.home()/'kevin';scripts=Path(__file__).resolve().parent
out=root/'eval_videos/josh_native_scene_review_20261221';out.mkdir(exist_ok=True)
gpu=sys.argv[1];clips=sys.argv[2:];state={'pid':os.getpid(),'gpu':gpu,'clips':clips,'done':[],'complete':False,'started':time.time()}
receipt=out/('batch_'+clips[0]+'.json')
def save():receipt.write_text(json.dumps(state,indent=2))
save();reserved=False
try:
 selected=subprocess.check_output(['python3',str(scripts/'gpu_slots.py'),'reserve','--owner',str(os.getpid()),'--count','1','--mb','4000','--gpu',gpu],text=True).strip();assert selected==gpu;reserved=True
 os.environ.update(CUDA_VISIBLE_DEVICES=gpu,MUJOCO_EGL_DEVICE_ID=gpu,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',XLA_PYTHON_CLIENT_PREALLOCATE='false')
 for clip in clips:
  state['active']=clip;save()
  for env,script in [('motion_josh','export_josh_native_scene.py'),('demo_gvhmr','render_josh_native_scene.py')]:
   with (out/f'{clip}_{script}.log').open('w') as log:
    subprocess.run([str(root/f'envs/{env}/bin/python'),'-u',str(scripts/script),clip],stdout=log,stderr=subprocess.STDOUT,check=True)
  assert json.loads((out/clip/'render_receipt.json').read_text())['complete']
  state['done'].append(clip);save()
 state.update(complete=True,active=None)
except Exception as e:state['error']=repr(e);raise
finally:
 state['finished']=time.time();save()
 if reserved:subprocess.run(['python3',str(scripts/'gpu_slots.py'),'release','--owner',str(os.getpid()),'--gpu',gpu],check=True)
