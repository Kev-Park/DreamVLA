"""Move inferred side walls outside the observed room and rerender changed clips."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from reconstruct_demo_environment import generate

ROOT=Path.home()/'kevin'; OUT=ROOT/'eval_videos/demo_reconstruction_v3'


def main():
    status={'pid':os.getpid(),'complete':False,'clips_repaired':[]}
    path=OUT/'appearance_revision.json'; path.write_text(json.dumps(status))
    reserved=False; registry=ROOT/'dline/gpu_slots.json'
    try:
        while True:
            state=json.loads((OUT/'environment_controller.json').read_text())
            if state.get('error'): raise RuntimeError(state['error'])
            if state.get('complete'): break
            if not Path('/proc',str(state['pid'])).exists(): raise RuntimeError('Environment controller stopped')
            time.sleep(5)
        with (ROOT/'dline/gpu_slots.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            entries=json.loads(registry.read_text())
            assert not any(e['gpu']==8 and Path('/proc',str(e['owner'])).exists() for e in entries)
            registry.write_text(json.dumps(entries+[dict(owner=os.getpid(),gpu=8,mb=4000,study='demo_room_envelope_correction')]))
            reserved=True
        for clip in range(1,7):
            folder=OUT/f'clip{clip:02d}'; file=folder/'environment/parameters.json'
            params=json.loads(file.read_text()); surfaces={s['name']:s for s in params['surfaces']}
            a,b=np.array(surfaces['curtains']['corners'])[:2]; C=np.array(params['camera']['position']); scale=params['background_robot']['scale']
            along=b-a; along/=np.linalg.norm(along); inward=np.cross(along,[0,0,1.])
            if np.dot(inward,C-(a+b)/2)<0: inward=-inward
            a=a-along*3*scale; b=b+along*3*scale; fa=a+inward*4*scale; fb=b+inward*4*scale; roof=np.array([0,0,3.2*scale])
            corners={'inferred_left_wall':[a,fa,fa+roof,a+roof], 'inferred_right_wall':[fb,b,b+roof,fb+roof], 'inferred_ceiling':[a+roof,b+roof,fb+roof,fa+roof]}
            if all(np.allclose(surfaces[name]['corners'],values) for name,values in corners.items()): continue
            for name,values in corners.items(): surfaces[name]['corners']=np.array(values).tolist()
            params['provenance']['room_envelope_correction']='side boundaries extended beyond the observed camera view'
            file.write_text(json.dumps(params,indent=2)); generate(folder,params)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='8',MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID='8',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
            subprocess.run([str(ROOT/'envs/demo_gvhmr/bin/python'),str(Path(__file__).with_name('render_demo_reconstruction.py')),'--clip',str(clip),'--output-root',str(OUT)],env=env,check=True)
            status['clips_repaired'].append(clip); path.write_text(json.dumps(status))
        status['complete']=True
    except Exception as exc:
        status['error']=str(exc)
        raise
    finally:
        status['finished']=time.time(); path.write_text(json.dumps(status,indent=2))
        if reserved:
            with (ROOT/'dline/gpu_slots.lock').open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                registry.write_text(json.dumps([e for e in json.loads(registry.read_text()) if e['owner']!=os.getpid()]))


if __name__=='__main__': main()
