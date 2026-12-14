"""Render six independent views on a reviewed CPU mask, preserving receipts."""
import argparse, concurrent.futures, json, os, subprocess, sys, time
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
for key in ('assemblies','rooms','destination'):p.add_argument(key,type=Path)
p.add_argument('--cores',type=int,nargs=6,required=True)
a=p.parse_args()
assert len(set(a.cores))==6
a.destination.mkdir(parents=True,exist_ok=False)
started=time.time()
def run(clip):
    name=f'clip{clip:02d}';worker=a.destination/'workers'/name
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',XLA_PYTHON_CLIENT_PREALLOCATE='false')
    command=['taskset','-c',str(a.cores[clip-1]),sys.executable,str(Path(__file__).with_name('render_demo_parametric_room.py')),str(a.assemblies),str(a.rooms),str(worker),'--clips',str(clip)]
    with (a.destination/f'{name}.log').open('w') as log:
        result=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
    receipt=worker/name/'render_receipt.json'
    if result.returncode or not receipt.exists():raise RuntimeError(f'{name} render failed: {result.returncode}')
    (a.destination/name).symlink_to((worker/name).resolve(),target_is_directory=True)
    print('CLIP_COMPLETE',clip,flush=True)
    return dict(clip=clip,core=a.cores[clip-1],receipt=str(receipt),returncode=result.returncode)
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    futures=[pool.submit(run,clip) for clip in range(1,7)]
    results=[f.result() for f in futures]
(a.destination/'batch_receipt.json').write_text(json.dumps(dict(complete=True,started=started,finished=time.time(),results=results),indent=2))
