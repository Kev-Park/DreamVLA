"""Run one manually resource-reviewed depth pass with startup reservation."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);a=p.parse_args()
scripts=Path(__file__).resolve().parent
reservation=['python3',str(scripts/'gpu_slots.py'),'--owner',str(os.getpid()),'--gpu',str(a.gpu)]
selected=subprocess.check_output([*reservation,'reserve','--count','1','--mb','14000'],text=True).strip()
if selected!=str(a.gpu):raise RuntimeError('Reviewed GPU has no reservable memory; no inference launched')
try:
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),XLA_PYTHON_CLIENT_PREALLOCATE='false',
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    subprocess.run([sys.executable,str(scripts/'extract_demo_moge_evidence.py'),'infer'],env=env,check=True)
finally:
    subprocess.run([*reservation,'release'],check=True)
