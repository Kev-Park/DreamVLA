"""Complete room candidates on GPU8 as GPU6 finishes each motion clip."""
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
    status={'pid':os.getpid(),'stage':'waiting_for_motion','clips':[],'complete':False}
    receipt=OUT/'environment_controller.json'
    if receipt.exists():
        previous=json.loads(receipt.read_text())
        if previous.get('finished'):
            status['clips']=previous.get('clips',[])
    registry=ROOT/'dline/gpu_slots.json'; reserved=False
    try:
        def wait_for_clip(clip):
            while not (OUT/f'clip{clip:02d}/render_receipt.json').exists():
                motion=json.loads((OUT/'controller.json').read_text())
                if motion.get('error'): raise RuntimeError(motion['error'])
                if not Path('/proc',str(motion['pid'])).exists(): raise RuntimeError('Motion controller exited before clip was ready')
                status['stage']=f'waiting_for_clip_{clip}'
                (OUT/'environment_controller.json').write_text(json.dumps(status,indent=2))
                time.sleep(5)
        pending=[clip for clip in [5,3,1,2,4,6] if clip not in status['clips']]
        if pending: wait_for_clip(pending[0])
        else:
            status['complete']=True
            return
        with (ROOT/'dline/gpu_slots.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            entries=json.loads(registry.read_text())
            assert not any(x['gpu']==8 and Path('/proc',str(x['owner'])).exists() for x in entries)
            registry.write_text(json.dumps(entries+[dict(owner=os.getpid(),gpu=8,mb=4000,study='demo_environment_v2')]))
            reserved=True
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='8',MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID='8',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
        for clip in [5,3,1,2,4,6]:
            if clip in status['clips']: continue
            wait_for_clip(clip)
            status['clip']=clip
            for script in ['reconstruct_demo_environment.py','render_demo_reconstruction.py']:
                if script.startswith('reconstruct') and (OUT/f'clip{clip:02d}/environment/receipt.json').exists(): continue
                status['stage']=script
                (OUT/'environment_controller.json').write_text(json.dumps(status,indent=2))
                cmd=[str(ROOT/'envs/demo_gvhmr/bin/python'),'-u',str(Path(__file__).with_name(script)),'--clip',str(clip)]
                if script.startswith('render'): cmd+=['--output-root',str(OUT)]
                with (OUT/f'environment{clip:02d}.log').open('a') as log:
                    subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            status['clips'].append(clip)
        status['complete']=True
    except Exception as exc:
        status['error']=str(exc)
        raise
    finally:
        status['finished']=time.time()
        (OUT/'environment_controller.json').write_text(json.dumps(status,indent=2))
        if reserved:
            with (ROOT/'dline/gpu_slots.lock').open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                registry.write_text(json.dumps([x for x in json.loads(registry.read_text()) if x['owner']!=os.getpid()]))


if __name__=='__main__': main()
