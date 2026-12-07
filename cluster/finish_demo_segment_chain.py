"""Wait for identified segment workers, then run guarded merge and grasp audit."""
import argparse,json,subprocess,sys,time,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('reference',type=Path);p.add_argument('destination',type=Path);p.add_argument('--segment',nargs=3,action='append',required=True);a=p.parse_args()
scripts=Path(__file__).resolve().parent;dst=a.destination.resolve();log=dst.parent/(dst.name+'_finish_state.json');log.parent.mkdir(parents=True,exist_ok=True)
for folder,first,last in a.segment:
 folder=Path(folder).resolve()
 while not (folder/'wholebody_repair_audit.json').exists() and not (folder/'segment_export.json').exists():
  if (folder/'repair_failure.json').exists():raise RuntimeError('Segment failed: '+str(folder))
  workers=[]
  for proc in Path('/proc').glob('[0-9]*'):
   try:
    cmd=(proc/'cmdline').read_bytes().split(b'\0')
    if proc.stat().st_uid==os.getuid() and str(folder).encode() in cmd and any(x.endswith((b'/repair_demo_wholebody.py',b'/repair_demo_crate.py',b'/export_demo_repair_segment.py')) for x in cmd):workers.append(int(proc.name))
   except OSError:pass
  if not workers:raise RuntimeError('No live worker or validated receipt: '+str(folder))
  log.write_text(json.dumps(dict(stage='waiting_for_segment',folder=str(folder),pids=workers),indent=2));time.sleep(15)
command=[sys.executable,str(scripts/'merge_demo_validated_segments.py'),str(a.reference.resolve()),str(dst)]
for segment in a.segment:command+=['--segment',*segment]
log.write_text(json.dumps(dict(stage='merging',command=command),indent=2));subprocess.run(command,check=True)
settings=json.loads((dst/'manual_path_edits.json').read_text());import numpy as np
count=len(np.load(dst/'g1_motion.npz')['qpos']);first=settings['contact_frame'];last=settings.get('release_start',count)-1
log.write_text(json.dumps(dict(stage='grasp_audit',frame_range=[first,last]),indent=2))
subprocess.run([sys.executable,str(scripts/'audit_demo_grasp_sequence.py'),str(dst),'--frame-range',str(first),str(last)],check=True)
result=json.loads((dst/'grasp_sequence_audit.json').read_text())
log.write_text(json.dumps(dict(stage='audits_complete',gravity_failures=result['gravity_failures'],visual_review_pending=True,viewer_promoted=False),indent=2))
if result['gravity_failures']:raise RuntimeError('Held sequence has unsupported frames')
