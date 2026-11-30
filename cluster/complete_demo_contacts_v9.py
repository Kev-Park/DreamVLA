"""Serial fitting and audit, with durable failure/completion receipts."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT=Path.home()/'kevin'
OUT=ROOT/'eval_videos/demo_reconstruction_v9'
CODE=Path(__file__).parent
PYTHON=ROOT/'envs/demo_gvhmr/bin/python'


def main():
    OUT.mkdir(exist_ok=True)
    state=dict(pid=os.getpid(),complete=False,clips=[],fitted=[],started=time.time())
    def save():
        temporary=OUT/'contact_controller.tmp'
        temporary.write_text(json.dumps(state,indent=2));temporary.replace(OUT/'contact_controller.json')
    try:
        for name in ['shared_scene.json','material_provenance.json']:
            shutil.copy2(ROOT/'eval_videos/demo_reconstruction_v8'/name,OUT/name)
        for clip in range(1,7):
            state.update(active_clip=clip,stage='continuous_contact_fit');save()
            folder=OUT/f'clip{clip:02d}'
            receipt=folder/'contact_fit.json'
            if not receipt.exists() or not json.loads(receipt.read_text()).get('complete'):
                with (OUT/f'clip{clip:02d}.log').open('a') as log:
                    subprocess.run([str(PYTHON),'-u',str(CODE/'fit_demo_contacts_v9.py'),'--clip',str(clip)],stdout=log,stderr=subprocess.STDOUT,check=True)
            # An independently completed integration clip needs its immutable
            # inventory copied too; motion receipts are never inherited.
            if not (folder/'scene_inventory.json').exists():
                shutil.copy2(ROOT/f'eval_videos/demo_reconstruction_v8/clip{clip:02d}/scene_inventory.json',folder/'scene_inventory.json')
            state['fitted'].append(clip);save()
        state.update(stage='full_scene_stored_pose_audit');save()
        with (OUT/'audit.log').open('w') as log:
            subprocess.run([str(PYTHON),'-u',str(CODE/'audit_demo_room_v6.py'),'--root',str(OUT)],stdout=log,stderr=subprocess.STDOUT,check=True)
        state.update(complete=True,stage='fit_and_audit_complete_render_pending')
    except Exception as exc:
        state['error']=str(exc);raise
    finally:
        state['finished']=time.time();save()


if __name__=='__main__':main()
