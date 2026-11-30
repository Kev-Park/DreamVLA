"""Serial fitting and audit, with durable failure/completion receipts."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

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
        def fit(clip):
            folder=OUT/f'clip{clip:02d}'
            receipt=folder/'contact_fit.json'
            if not receipt.exists() or not json.loads(receipt.read_text()).get('complete'):
                with (OUT/f'clip{clip:02d}.log').open('a') as log:
                    mask=['92,94','96,98','100,102'][(clip-1)%3]
                    subprocess.run(['taskset','-c',mask,str(PYTHON),'-u',str(CODE/'fit_demo_contacts_v9.py'),'--clip',str(clip)],stdout=log,stderr=subprocess.STDOUT,check=True)
            # An independently completed integration clip needs its immutable
            # inventory copied too; motion receipts are never inherited.
            if not (folder/'scene_inventory.json').exists():
                shutil.copy2(ROOT/f'eval_videos/demo_reconstruction_v8/clip{clip:02d}/scene_inventory.json',folder/'scene_inventory.json')
            return clip
        state.update(stage='continuous_contact_fit',worker_count=3);save()
        with ThreadPoolExecutor(max_workers=3) as pool:
            pending=[pool.submit(fit,clip) for clip in range(1,7)]
            for future in as_completed(pending):
                state['fitted'].append(future.result());save()
        if not any((OUT/f'clip{clip:02d}/contact_outlier_repair.json').exists() for clip in range(1,7)):
            state.update(stage='bounded_contact_outlier_repair');save()
            with (OUT/'outlier_repair.log').open('w') as log:
                subprocess.run([str(PYTHON),'-u',str(CODE/'repair_demo_contact_outliers_v9.py')],stdout=log,stderr=subprocess.STDOUT,check=True)
        elif not all((OUT/f'clip{clip:02d}/contact_outlier_repair.json').exists() for clip in range(1,7)):
            raise RuntimeError('Partial repair requires review before resuming')
        state.update(stage='full_scene_stored_pose_audit');save()
        with (OUT/'audit.log').open('w') as log:
            subprocess.run([str(PYTHON),'-u',str(CODE/'audit_demo_room_v6.py'),'--root',str(OUT)],stdout=log,stderr=subprocess.STDOUT,check=True)
        state.update(stage='numeric_comparison');save()
        subprocess.run([str(PYTHON),'-u',str(CODE/'summarize_demo_contacts_v9.py')],check=True)
        state.update(complete=True,stage='fit_and_audit_complete_render_pending')
    except Exception as exc:
        state['error']=str(exc);raise
    finally:
        state['finished']=time.time();save()


if __name__=='__main__':main()
