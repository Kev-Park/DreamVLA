"""One manually reviewed SAM3D proposal run with owned GPU reservation."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);a=p.parse_args()
root=Path.home()/'kevin';scripts=Path(__file__).resolve().parent
reservation=['python3',str(scripts/'gpu_slots.py'),'--owner',str(os.getpid()),'--gpu',str(a.gpu)]
selected=subprocess.check_output([*reservation,'reserve','--count','1','--mb','44000'],text=True).strip()
if selected!=str(a.gpu):raise RuntimeError('Reviewed GPU cannot fit proposal reservation; not launched')
try:
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),CONDA_PREFIX=sys.prefix,CUDA_HOME=sys.prefix,
        LIDRA_SKIP_INIT='true',XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        WARP_CACHE_PATH=str(root/'cache/demo_warp'),HF_HOME=str(root/'cache/demo_hf_public'),
        TORCH_HOME=str(root/'cache/demo_torch'),XDG_CACHE_HOME=str(root/'cache/demo_xdg'),
        MPLCONFIGDIR=str(root/'cache/demo_matplotlib'),HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
    env['PATH']=str(Path(sys.prefix)/'bin')+os.pathsep+env.get('PATH','')
    subprocess.run([sys.executable,str(scripts/'demo_sam3d_v12.py'),'infer'],env=env,check=True)
finally:
    subprocess.run([*reservation,'release'],check=True)
