"""Own-job sequential recovery controller using the existing GPU lease registry."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path.home()/'kevin'
OUT = ROOT/'eval_videos/demo_reconstruction'


def main():
    assert (OUT/'setup.complete').exists()
    assert (OUT/'assets.exit').read_text().strip() == '0'
    registry = ROOT/'dline/gpu_slots.json'
    owner = os.getpid()
    gpu = 6
    with (ROOT/'dline/gpu_slots.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries = json.loads(registry.read_text())
        live = [x for x in entries if Path('/proc',str(x['owner'])).exists()]
        assert not any(x['gpu']==gpu for x in live)
        registry.write_text(json.dumps(entries+[dict(owner=owner,gpu=gpu,mb=30000,study='demo_reconstruction')]))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', XLA_PYTHON_CLIENT_PREALLOCATE='false')
    receipt = dict(pid=owner,gpu=gpu,started=time.time(),clips=[],complete=False)
    try:
        for clip in range(1,7):
            command = [str(ROOT/'envs/demo_gvhmr/bin/python'), '-u',
                       str(Path(__file__).with_name('recover_demo_human.py')), '--clip',str(clip)]
            receipt['active_clip'] = clip
            (OUT/'controller.json').write_text(json.dumps(receipt,indent=2))
            with (OUT/f'clip{clip:02d}.log').open('a') as log:
                result = subprocess.run(command, env=env, stdout=log,stderr=subprocess.STDOUT)
            receipt['clips'].append(dict(clip=clip,exit_code=result.returncode))
            if result.returncode:
                raise RuntimeError(f'clip{clip:02d} exited {result.returncode}')
            assert (OUT/f'clip{clip:02d}/human_receipt.json').exists()
        receipt['complete'] = True
    except Exception as exc:
        receipt['error'] = str(exc)
        raise
    finally:
        receipt['finished'] = time.time()
        (OUT/'controller.json').write_text(json.dumps(receipt,indent=2))
        with (ROOT/'dline/gpu_slots.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            entries = json.loads(registry.read_text())
            registry.write_text(json.dumps([x for x in entries if x['owner']!=owner]))


if __name__ == '__main__':
    main()
