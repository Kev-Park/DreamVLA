"""Record completion/failure of owned reconstruction segments; audit completed fits.

Read-only toward fitting workers. Never restarts or terminates jobs, changes
resource allocations, or promotes a candidate into the viewer.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def run(base, manifest=None):
    jobs = [(kind, clip, start, end, core)
            for kind in ('reverse1', 'forward5')
            for clip, contact, last, core in [('05', 110, 284, 92), ('06', 85, 257, 94)]
            for start, end in [(contact, 0 if kind == 'reverse1' else last)]]
    if manifest is not None:
        jobs=json.loads(manifest.read_text())
    terminal = {}
    while len(terminal) < len(jobs):
        states = []
        for kind, clip, start, end, core in jobs:
            key = kind + '/' + clip
            folder = base / ('demo_reconstruction_v12_crate_' + kind) / ('clip' + clip)
            row = dict(segment=key, folder=str(folder), expected_frames=abs(end-start)+1)
            try:
                rows = json.loads((folder/'repair_rows.json').read_text())
                row.update(fitted_frames=len(rows), latest=rows[-1],
                           seconds_since_progress=time.time()-(folder/'repair_rows.json').stat().st_mtime)
            except (OSError, ValueError):
                pass
            failure = folder/'repair_failure.json'
            receipt = folder/'wholebody_repair_audit.json'
            if failure.exists():
                terminal[key] = dict(state='rejected', failure=json.loads(failure.read_text()))
            elif receipt.exists() and key not in terminal:
                fit = json.loads(receipt.read_text())
                # Audit precisely the fitted range, never the untouched seed.
                if kind != 'forward5':
                    with (folder/'segment_audit.log').open('w') as log:
                        result = subprocess.run(['taskset', '-c', str(core), sys.executable,
                            str(Path(__file__).with_name('audit_demo_trajectory_collisions.py')),
                            str(folder), '--frame-range', str(start), str(end)], stdout=log, stderr=subprocess.STDOUT)
                    if result.returncode:
                        terminal[key] = dict(state='audit_failed', exit_code=result.returncode)
                audit = folder/'dense_collision_audit.json'
                if audit.exists():
                    geometry=json.loads(audit.read_text())
                    terminal[key] = dict(state='segment_checked', fit_valid=fit['candidate_valid'],
                        geometry_pass=geometry['geometry_pass'], max_penetration_m=geometry['max_penetration_m'],
                        full_motion_validated=False, visual_review_required=True)
            if key not in terminal:
                session='crate_'+kind+'_'+clip+'_kevin'
                live=subprocess.run(['tmux','has-session','-t',session],capture_output=True).returncode==0
                if not live:
                    terminal[key]=dict(state='worker_exited_without_complete_audit', log=str(base/(session+'.log')))
                else:
                    row['state']='running' if row.get('seconds_since_progress',0)<600 else 'running_without_recent_progress'
            row.update(terminal.get(key,{}));states.append(row)
        status=base/('crate_segment_watch_status.json' if manifest is None else manifest.stem+'_status.json')
        temporary=status.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(updated=time.time(), viewer_promoted=False, segments=states),indent=2))
        temporary.replace(status)
        print(json.dumps(states),flush=True)
        if len(terminal)<len(jobs):time.sleep(30)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--base',type=Path,default=Path.home()/'kevin/eval_videos');parser.add_argument('--manifest',type=Path)
    args=parser.parse_args();run(args.base,args.manifest)
