"""Finish each recovered clip and record terminal failures without silent retries."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path.home()/'kevin'
OUT=ROOT/'eval_videos/demo_reconstruction'


def main():
    assert (OUT/'renderer_install.exit').read_text().strip()=='0'
    registry=ROOT/'dline/gpu_slots.json'; owner=os.getpid(); gpu=8
    with (ROOT/'dline/gpu_slots.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        entries=json.loads(registry.read_text())
        assert not any(x['gpu']==gpu and Path('/proc',str(x['owner'])).exists() for x in entries)
        registry.write_text(json.dumps(entries+[dict(owner=owner,gpu=gpu,mb=4000,study='demo_reconstruction_render')]))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID=str(gpu),
             OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
    status=dict(pid=owner,gpu=gpu,complete=False,clips=[])
    python=ROOT/'envs/demo_gvhmr/bin/python'
    try:
        for clip in range(1,7):
            folder=OUT/f'clip{clip:02d}'
            status['active_clip']=clip
            (OUT/'finish_controller.json').write_text(json.dumps(status,indent=2))
            while not (folder/'human_receipt.json').exists():
                recovery=json.loads((OUT/'controller.json').read_text())
                if recovery.get('error') or recovery.get('finished') or not Path('/proc',str(recovery['pid'])).exists():
                    raise RuntimeError(f'No human motion for clip{clip}: recovery stopped')
                time.sleep(10)
            with (OUT/f'finish{clip:02d}.log').open('a') as log:
                for script in ['retarget_demo_g1.py','build_demo_scene.py','render_demo_reconstruction.py']:
                    result=subprocess.run([str(python),'-u',str(Path(__file__).with_name(script)),
                        '--clip',str(clip)],env=env,stdout=log,stderr=subprocess.STDOUT)
                    if result.returncode: raise RuntimeError(f'{script} clip{clip} exited {result.returncode}')
            status['clips'].append(clip)
        status['complete']=True
    except Exception as exc:
        status['error']=str(exc)
        raise
    finally:
        status['finished']=time.time()
        (OUT/'finish_controller.json').write_text(json.dumps(status,indent=2))
        with (ROOT/'dline/gpu_slots.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            entries=json.loads(registry.read_text())
            registry.write_text(json.dumps([x for x in entries if x['owner']!=owner]))


if __name__=='__main__':
    main()
