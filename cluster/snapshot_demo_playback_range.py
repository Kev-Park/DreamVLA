"""Freeze a completed range from a live playback repair for independent audit."""
import argparse,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--frame-range',nargs=2,type=int,required=True);a=p.parse_args()
src=a.source.resolve();dst=a.destination.resolve();raw=(src/'playback_progress.json').read_bytes();receipt=json.loads(raw);first,last=a.frame_range
rows=[r for r in receipt['transitions'] if first<=r['frame']<=last]
if [r['frame'] for r in rows]!=list(range(first,last+1)):raise ValueError('Missing or duplicate transitions')
if any(r['minimum_ccd_fraction']<1-1e-12 or not r['endpoints_unchanged'] or r['max_offset_m']>.02 for r in rows):raise ValueError('Unvalidated transition')
dst.mkdir(parents=True,exist_ok=False);files={}
for row in rows:
 name=f"transition_{row['frame']:04d}.npz";path=src/name
 if path.exists():
  files[name]=hashlib.sha256(path.read_bytes()).hexdigest();(dst/name).symlink_to(path)
 elif row['nodes']!=2:raise ValueError('Missing corrected transition')
receipt.update(transitions=rows,candidate_only=True,source_snapshot=str(src),source_receipt_sha256=hashlib.sha256(raw).hexdigest(),transition_sha256=files)
(dst/'playback_progress.json').write_text(json.dumps(receipt,indent=2));print('SNAPSHOT_COMPLETE',first,last,flush=True)
