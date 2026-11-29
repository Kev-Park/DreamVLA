"""Run isolated motion-refinement candidates, retaining the complete first pass."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path.home()/'kevin'
VERSION=os.environ.get('DEMO_RECONSTRUCTION_VERSION','2')
OUT=ROOT/f'eval_videos/demo_reconstruction_v{VERSION}'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    registry=ROOT/'dline/gpu_slots.json'; owner=os.getpid(); gpu=6
    with (ROOT/'dline/gpu_slots.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        entries=json.loads(registry.read_text())
        assert not any(x['gpu']==gpu and Path('/proc',str(x['owner'])).exists() for x in entries)
        registry.write_text(json.dumps(entries+[dict(owner=owner,gpu=gpu,mb=6000,study='demo_reconstruction_v2')]))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID=str(gpu),
             OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
    status=dict(pid=owner,gpu=gpu,complete=False,clips=[],started=time.time())
    python=ROOT/'envs/demo_gvhmr/bin/python'
    try:
        for clip in [5,3,1,2,4,6]:
            status['active_clip']=clip
            for script in ['refine_demo_human.py','retarget_demo_g1.py','build_demo_scene.py','render_demo_reconstruction.py']:
                status['stage']=script
                (OUT/'controller.json').write_text(json.dumps(status,indent=2))
                command=[str(python),'-u',str(Path(__file__).with_name(script)),'--clip',str(clip)]
                if script!='refine_demo_human.py': command+=['--output-root',str(OUT)]
                with (OUT/f'clip{clip:02d}.log').open('a') as log:
                    subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            status['clips'].append(clip)
        status['complete']=True
    except Exception as exc:
        status['error']=str(exc)
        raise
    finally:
        status['finished']=time.time()
        (OUT/'controller.json').write_text(json.dumps(status,indent=2))
        with (ROOT/'dline/gpu_slots.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            registry.write_text(json.dumps([x for x in json.loads(registry.read_text()) if x['owner']!=owner]))


if __name__=='__main__':
    main()
