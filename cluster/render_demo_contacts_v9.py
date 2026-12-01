"""Render completed v9 candidates after an explicit allocation review."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path.home()/'kevin'
OUT=ROOT/'eval_videos/demo_reconstruction_v9'
CODE=Path(__file__).parent


def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-root',type=Path,default=OUT)
    OUT=parser.parse_args().output_root
    controller=json.loads((OUT/'contact_controller.json').read_text())
    assert controller.get('complete') and 'error' not in controller
    owner=os.getpid();registry=ROOT/'dline/gpu_slots.json'
    with (ROOT/'dline/gpu_slots.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);entries=json.loads(registry.read_text())
        assert not any(e['gpu']==0 and Path('/proc',str(e['owner'])).exists() for e in entries)
        registry.write_text(json.dumps(entries+[dict(owner=owner,gpu=0,mb=1500,study=OUT.name+'_render')]))
    state=dict(pid=owner,complete=False,clips=[],started=time.time())
    def save():
        tmp=OUT/'environment_controller.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(OUT/'environment_controller.json')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
    try:
        for clip in range(1,7):
            for script in ['render_demo_reconstruction.py','render_demo_room_v6.py']:
                state.update(active_clip=clip,stage=script);save()
                with (OUT/f'render_clip{clip:02d}.log').open('a') as log:
                    subprocess.run([str(ROOT/'envs/demo_gvhmr/bin/python'),'-u',str(CODE/script),'--clip',str(clip),'--output-root',str(OUT)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            state['clips'].append(clip);save()
        state['complete']=True
    except Exception as exc:
        state['error']=str(exc);raise
    finally:
        state['finished']=time.time();save()
        with (ROOT/'dline/gpu_slots.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            registry.write_text(json.dumps([e for e in json.loads(registry.read_text()) if e['owner']!=owner]))


if __name__=='__main__':main()
