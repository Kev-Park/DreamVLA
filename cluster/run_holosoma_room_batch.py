"""Bounded disjoint render shard; each completed clip has terminal receipts."""
import argparse,json,os,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);p.add_argument('--gpu',type=int,required=True);a=p.parse_args()
root=Path.home()/'kevin';scripts=Path(__file__).resolve().parent;out=root/'eval_videos/motion_room_comparison_20261221';out.mkdir(exist_ok=True)
jobs=[(m,f'clip{i:02d}') for i in range(1,7) for m in ['sam3d','gem','josh']][a.shard::4]
state={'pid':os.getpid(),'gpu':a.gpu,'jobs':jobs,'complete':False,'done':[],'started':time.time()}
def save():(out/f'shard{a.shard}.json').write_text(json.dumps(state,indent=2))
save();reserved=False
try:
 gpu=subprocess.check_output(['python3',str(scripts/'gpu_slots.py'),'reserve','--owner',str(os.getpid()),'--count','1','--mb','8000','--gpu',str(a.gpu)],text=True).strip();assert gpu==str(a.gpu);reserved=True
 os.environ['EMBER_ROOM_RENDER_RESERVATION_OWNER']=str(os.getpid())
 for method,clip in jobs:
  state['active']=[method,clip];save();dest=out/method/clip
  if not (dest/'audit.json').exists():
   with (out/f'{method}_{clip}_export.log').open('w') as log:
    subprocess.run([str(root/'envs/demo_gvhmr/bin/python'),'-u',str(scripts/'export_holosoma_room_comparison.py'),method,clip],stdout=log,stderr=subprocess.STDOUT,check=True)
  assert not (dest/'render').exists(),'Existing render requires explicit terminal-state review'
  with (out/f'{method}_{clip}_render.log').open('w') as log:
   subprocess.run([str(root/'envs/sam3d_objects/bin/python'),'-u',str(scripts/'render_holosoma_room_comparison.py'),method,clip,'--gpu',str(a.gpu)],stdout=log,stderr=subprocess.STDOUT,check=True)
  assert json.loads((dest/'render/render_receipt.json').read_text())['complete']
  state['done'].append([method,clip]);save()
 state.update(complete=True,active=None)
except Exception as e:state['error']=repr(e);raise
finally:
 state['finished']=time.time();save()
 if reserved:subprocess.run(['python3',str(scripts/'gpu_slots.py'),'release','--owner',str(os.getpid()),'--gpu',str(a.gpu)],check=True)
