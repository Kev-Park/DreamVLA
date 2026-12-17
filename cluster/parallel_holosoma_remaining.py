"""Finish clips 02-06 while preserving the already-running clip01 worker."""
import concurrent.futures
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

parent=int(sys.argv[1])
root=Path.home()/'kevin'
study=root/'eval_videos/motion_extraction_20261217/holosoma_gem'
proc=Path(f'/proc/{parent}')
assert proc.stat().st_uid==os.getuid()
cmd=proc.joinpath('cmdline').read_bytes().replace(b'\0',b' ').decode()
assert cmd.startswith('bash ') and cmd.strip().endswith('/cluster/run_gem_holosoma.sh'),cmd
start=proc.joinpath('stat').read_text().rsplit(')',1)[1].split()[19]
children=[]
for p in Path('/proc').glob('[0-9]*'):
 try:
  if int(p.joinpath('stat').read_text().rsplit(')',1)[1].split()[1])==parent:
   children.append(p.joinpath('cmdline').read_bytes().replace(b'\0',b' ').decode())
 except (OSError,ValueError):pass
assert len(children)==1 and '--task-name clip01 ' in children[0],children
os.kill(parent,signal.SIGSTOP)
receipt={'serial_parent':parent,'start_ticks':start,'paused_scheduling_only':True,
         'clip01_worker_preserved':children[0],'clips':{}}
path=study/'parallel_receipt.json'
path.write_text(json.dumps(receipt,indent=2))
def run(clip):
 with (study/f'logs/{clip}.log').open('w') as log:
  result=subprocess.run([str(Path.home()/'.holosoma_deps/miniconda3/envs/hsretargeting/bin/python'),
   '-u','examples/robot_retarget.py','--task-type','robot_only','--data-format','smplx',
   '--task-name',clip,'--data-path',str(study/'inputs'),'--save-dir',str(study/'motions')],
   cwd=root/'holosoma/src/holosoma_retargeting/holosoma_retargeting',stdout=log,stderr=subprocess.STDOUT)
 return clip,result.returncode
try:
 with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
  for future in concurrent.futures.as_completed([pool.submit(run,f'clip{i:02d}') for i in range(2,7)]):
   clip,code=future.result();receipt['clips'][clip]=code;path.write_text(json.dumps(receipt,indent=2))
   print('RETARGET_FINISHED',clip,code,flush=True)
finally:
 if proc.exists() and proc.joinpath('stat').read_text().rsplit(')',1)[1].split()[19]==start:
  os.kill(parent,signal.SIGCONT)
 receipt['paused_scheduling_only']=False
 path.write_text(json.dumps(receipt,indent=2))
