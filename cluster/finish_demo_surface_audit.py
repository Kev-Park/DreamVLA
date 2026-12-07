"""Wait for one identified owned surface fit, then audit only complete output."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('sequence_folder',type=Path);p.add_argument('--pid',type=int,required=True);p.add_argument('--start-ticks',required=True);a=p.parse_args()
proc=Path('/proc')/str(a.pid)
def same_process():
    try:
        if proc.stat().st_uid!=os.getuid():return False
        return (proc/'stat').read_text().rsplit(')',1)[1].split()[19]==a.start_ticks
    except FileNotFoundError:return False
if not same_process():raise RuntimeError('Producer identity changed before watcher startup')
command=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode()
if 'fit_demo_ipc_surface.py' not in command or str(a.sequence_folder.resolve()) not in command:raise RuntimeError('Producer does not own the requested surface output')
receipt=dict(producer_pid=a.pid,start_ticks=a.start_ticks,source=str(a.source),sequence=str(a.sequence_folder),state='waiting',automatic_promotion=False)
path=a.sequence_folder/'completion_audit_controller.json'
def save():path.write_text(json.dumps(receipt,indent=2))
save()
while same_process():time.sleep(15)
try:
    if (a.sequence_folder/'repair_failure.json').exists():raise RuntimeError('Producer rejected a frame')
    sequence=a.sequence_folder/'surface_sequence_progress.npz';z=np.load(sequence);h=np.load(a.source/'human_parameters.npz')
    if not np.array_equal(z['frames'],np.arange(len(h['incam_body_pose']))):raise RuntimeError('Producer output is incomplete')
    if not np.isfinite(z['offsets']).all() or np.linalg.norm(z['offsets'],axis=-1).max()>.02:raise RuntimeError('Invalid surface displacement')
    receipt['state']='auditing';save()
    subprocess.run([sys.executable,str(Path(__file__).with_name('audit_demo_human_scene_mesh.py')),str(a.source),'--surface-sequence',str(sequence)],check=True)
    receipt['state']='audit_process_completed';receipt['note']='Inspect audit result; process completion is not a collision pass.';save()
except Exception as error:
    receipt['state']='rejected';receipt['reason']=str(error);save();raise
