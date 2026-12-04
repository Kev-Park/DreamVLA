"""Run the reviewed v12 scene stage with an owned, temporary GPU reservation."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root=Path.home()/'kevin';out=root/'eval_videos/demo_reconstruction_v12'
out.mkdir(exist_ok=True);registry=root/'dline/gpu_slots.json';owner=os.getpid()
state=dict(pid=owner,started=time.time(),stage='scene_build',complete=False)
def save():
    path=out/'controller.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2));tmp.replace(path)
with (root/'dline/gpu_slots.lock').open('a+') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX);entries=json.loads(registry.read_text())
    assert not any(e['gpu']==8 and Path('/proc',str(e['owner'])).exists() for e in entries)
    registry.write_text(json.dumps(entries+[dict(owner=owner,gpu=8,mb=2500,study='demo_v12_scene')]))
try:
    save()
    subprocess.run([sys.executable,str(Path(__file__).with_name('build_demo_scene_v12.py'))],check=True)
    state['stage']='novel_views';save()
    for c in range(1,7):
        subprocess.run([sys.executable,str(Path(__file__).with_name('render_demo_room_v6.py')),'--clip',str(c),'--output-root',str(out)],check=True)
    state.update(stage='scene_candidate_ready_sam3d_pending',complete=True)
except Exception as exc:
    state['error']=str(exc);raise
finally:
    state['finished']=time.time();save()
    with (root/'dline/gpu_slots.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);registry.write_text(json.dumps([e for e in json.loads(registry.read_text()) if e['owner']!=owner]))
