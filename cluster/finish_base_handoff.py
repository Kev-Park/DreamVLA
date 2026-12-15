"""Finish the already-started Adroit download, verify tensors, launch base eval."""
import argparse
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import shlex
import subprocess
import sys

p = argparse.ArgumentParser()
p.add_argument('--copy-pid', type=int, required=True)
p.add_argument('--stage-root', type=Path, required=True)
p.add_argument('--run', required=True)
p.add_argument('--base-checkpoint', required=True)
p.add_argument('--checkpoint-destination', required=True)
p.add_argument('--remote-pack', required=True)
p.add_argument('--remote-code', required=True)
a = p.parse_args()
if Path(a.run).name != a.run:
    p.error('--run must be a directory name')
for value in [a.remote_code, a.remote_pack, a.base_checkpoint, a.checkpoint_destination]:
    if not value.startswith('/'):
        p.error('Remote checkpoint, pack and code paths must be absolute Linux paths')
stage = a.stage_root.expanduser().resolve() / a.run
def failed(kind, value, trace):
    (stage/'phase').write_text('failed')
    sys.__excepthook__(kind, value, trace)
sys.excepthook = failed
kernel = ctypes.WinDLL('kernel32', use_last_error=True)
kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel.OpenProcess.restype = wintypes.HANDLE
kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
kernel.CloseHandle.argtypes = [wintypes.HANDLE]
handle = kernel.OpenProcess(0x100000, False, a.copy_pid)
if handle:
    try:
        assert kernel.WaitForSingleObject(handle, 3600000) == 0, 'Download did not finish within one hour'
    finally:
        kernel.CloseHandle(handle)
run = a.run
pack = stage/'verified_pack'
manifest = json.loads((pack/'manifest.json').read_text())
assert (pack/'trained.safetensors').stat().st_size > 6*1024**3
assert manifest['packed_keys']
flags = subprocess.CREATE_NO_WINDOW
host = 'sastrygrp-dvij@bluesclues.ist.berkeley.edu'
def call(argv, timeout=1200, cwd=None):
    print('Starting', argv[0], flush=True)
    subprocess.run(argv, check=True, timeout=timeout, creationflags=flags, cwd=cwd)
call(['scp','-q','-r','-o','BatchMode=yes','verified_pack',host+':'+a.remote_pack],cwd=stage)
call(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=20',host,
    '~/kevin/Isaac-GR00T/.venv/bin/python '+shlex.quote(a.remote_code+'/cluster/ckpt_transfer.py')+' unpack '+
    ' '.join(shlex.quote(value) for value in [a.remote_pack,a.base_checkpoint,a.checkpoint_destination])], timeout=600)
(stage/'phase').write_text('done')
call(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=20',host,
    'python3 '+shlex.quote(a.remote_code+'/cluster/bootstrap_epoch57.py')+' '+shlex.quote(run)],timeout=60)
(stage/'bootstrap.done').touch()
print('Verified base checkpoint delivered; evaluation bootstrapped',flush=True)
