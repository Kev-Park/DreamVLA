"""Complete a checked crate keypose, then merge, audit geometry and support."""
import argparse,json,subprocess,sys
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frame',type=int,required=True);p.add_argument('--cores',type=int,nargs=2,required=True);a=p.parse_args()
src=a.source.resolve();out=a.destination.resolve();scripts=Path(__file__).resolve().parent
geometry=json.loads((src/'dense_collision_audit.json').read_text());grasp=json.loads((src/f'grasp_wrench_{a.frame:04d}.json').read_text())
if not geometry['geometry_pass'] or geometry['frame_range']!=[a.frame,a.frame] or not grasp['all_static_trials_feasible']:raise ValueError('Keypose lacks independent geometry and support checks')
out.mkdir(parents=True,exist_ok=False);count=len(np.load(src/'g1_motion.npz')['qpos']);jobs=[]
for name,end,core in [('reverse',0,a.cores[0]),('forward',count-1,a.cores[1])]:
 dst=out/name/src.name;log=(out/(name+'.log')).open('w')
 command=['taskset','-c',str(core),sys.executable,str(scripts/'repair_demo_crate.py'),str(src),str(dst),'--frame-range',str(a.frame),str(end),'--fixed-start']
 child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT);jobs.append((name,child,log));(out/(name+'_process.json')).write_text(json.dumps(dict(pid=child.pid,command=command),indent=2))
results=[]
for name,child,log in jobs:
 code=child.wait();log.close();results.append(dict(segment=name,exit_code=code));(out/'worker_results.json').write_text(json.dumps(results,indent=2));print(results[-1],flush=True)
if any(x['exit_code'] for x in results):raise RuntimeError('Worker failed; preserved candidates, no merge')
merged=out/'merged'/src.name
subprocess.run(['taskset','-c',str(a.cores[0]),sys.executable,str(scripts/'merge_demo_validated_segments.py'),str(src),str(merged),'--segment',str(out/'reverse'/src.name),'0',str(a.frame),'--segment',str(out/'forward'/src.name),str(a.frame),str(count-1)],check=True)
settings=json.loads((src/'manual_path_edits.json').read_text());first=settings['contact_frame'];last=settings.get('release_start',count)-1
subprocess.run(['taskset','-c',str(a.cores[0]),sys.executable,str(scripts/'audit_demo_grasp_sequence.py'),str(merged),'--frame-range',str(first),str(last)],check=True)
report=json.loads((merged/'grasp_sequence_audit.json').read_text())
if report['gravity_failures']:raise RuntimeError('Merged held sequence has unsupported frames')
print('CRATE_GEOMETRY_AND_GRAVITY_PASS_VISUAL_REVIEW_REQUIRED',flush=True)
