"""Apply the existing bounded static grasp diagnostic to every held frame."""
import argparse,contextlib,io,json,runpy,sys
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--frame-range',type=int,nargs=2,required=True);a=p.parse_args()
folder=a.folder.resolve();first,last=a.frame_range
if not 0<=first<=last<len(np.load(folder/'g1_motion.npz')['qpos']):raise ValueError('Invalid held range')
rows=[];script=Path(__file__).with_name('audit_demo_grasp_wrench.py')
for f in range(first,last+1):
 sys.argv=[str(script),str(folder),'--frame',str(f)]
 with contextlib.redirect_stdout(io.StringIO()):runpy.run_path(str(script),run_name='__main__')
 row=json.loads((folder/f'grasp_wrench_{f:04d}.json').read_text());gravity=next((t for t in row['trials'] if t['axis']==-1),{})
 rows.append(dict(frame=f,gravity_feasible=gravity.get('feasible',False),supported_mass_kg=row['maximum_supported_mass_kg'],object_mass_kg=row['object_mass_kg'],all_disturbances_feasible=row['all_static_trials_feasible']))
 report=dict(frames=rows,frame_range=[first,last],complete=f==last,gravity_failures=[r['frame'] for r in rows if not r['gravity_feasible']],disturbance_failures=[r['frame'] for r in rows if not r['all_disturbances_feasible']],scope='Per-frame near-contact bounded static wrench diagnostic only; dynamics and force control not certified')
 temp=folder/'grasp_sequence_audit.tmp';temp.write_text(json.dumps(report,indent=2));temp.replace(folder/'grasp_sequence_audit.json')
 if f%20==0 or f==last:print('GRASP_FRAME',f,'gravity_failures',len(report['gravity_failures']),flush=True)
