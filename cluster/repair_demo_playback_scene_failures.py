"""Repair only transitions rejected by the independent static-box CCD audit."""
import argparse,json,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('playback',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
folder=a.playback.resolve();dst=a.destination.resolve();audit=json.loads((folder/'static_box_ccd_audit.json').read_text());playback=json.loads((folder/'playback_progress.json').read_text())
if not audit['complete']:raise RuntimeError('Independent audit is incomplete')
expected={row['frame'] for row in playback['transitions']}
if {row['frame'] for row in audit['transitions']}!=expected:raise RuntimeError('Audit transition coverage mismatch')
dst.mkdir(parents=True,exist_ok=False);rows=[];cluster=Path(__file__).parent
for frame in audit['failed_frames']:
    out=dst/f'transition_{frame:04d}'
    command=[sys.executable,str(cluster/'repair_demo_human_playback.py'),playback['source'],playback['sequence'],str(out),'--frame',str(frame)]
    with (dst/f'transition_{frame:04d}.log').open('w') as log:
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        scene_exit=None
        if result.returncode==0:
            result2=subprocess.run([sys.executable,str(cluster/'audit_demo_human_scene_mesh.py'),playback['source'],'--surface-sequence',playback['sequence'],'--surface-playback',str(out)],stdout=log,stderr=subprocess.STDOUT)
            scene_exit=result2.returncode
    row=dict(frame=frame,solver_exit=result.returncode,scene_audit_exit=scene_exit,candidate=str(out),audit_results_require_review=True)
    rows.append(row)
    (dst/'repair_queue_progress.json').write_text(json.dumps(dict(source=str(folder),complete=False,requested_frames=audit['failed_frames'],results=rows,automatic_promotion=False),indent=2));print(json.dumps(row),flush=True)
(dst/'repair_queue_progress.json').write_text(json.dumps(dict(source=str(folder),complete=True,requested_frames=audit['failed_frames'],results=rows,automatic_promotion=False),indent=2))
