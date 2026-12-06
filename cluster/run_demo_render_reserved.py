"""Run a reviewed headless render allocation and release only its reservation."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

p=argparse.ArgumentParser()
p.add_argument('--gpu',type=int,required=True)
p.add_argument('--clip',type=int,required=True)
p.add_argument('--output-root',type=Path,required=True)
p.add_argument('--frame-range',type=int,nargs=2)
a=p.parse_args()
directory=Path.home()/'kevin/dline';registry=directory/'gpu_slots.json';pid=os.getpid()
with (directory/'gpu_slots.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    entries=json.loads(registry.read_text())
    entries.append(dict(owner=pid,gpu=a.gpu,mb=2500,study='demo_reconstruction_render'))
    registry.write_text(json.dumps(entries))
try:
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID='0',
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',XLA_PYTHON_CLIENT_PREALLOCATE='false')
    command=[sys.executable,str(Path(__file__).with_name('render_demo_reconstruction.py')),
             '--clip',str(a.clip),'--output-root',str(a.output_root)]
    if a.frame_range:command+=['--frame-range',*map(str,a.frame_range)]
    subprocess.run(command,env=env,check=True)
finally:
    with (directory/'gpu_slots.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        entries=json.loads(registry.read_text())
        registry.write_text(json.dumps([e for e in entries if e.get('owner')!=pid]))
