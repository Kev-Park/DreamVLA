"""Run attributable read-only room registration diagnostics from a manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('destination', type=Path)
    a = p.parse_args()
    tasks = json.loads(a.manifest.read_text())
    if len({t['clip'] for t in tasks}) != len(tasks):
        raise ValueError('Duplicate clip')
    a.destination.mkdir(parents=True, exist_ok=False)
    scripts = Path(__file__).resolve().parent
    state = dict(complete=False, started=time.time(),
                 manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
                 tasks=tasks, results=[], motion_modified=False, promoted=False)
    def save():
        path = a.destination / 'progress.json'
        tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(state, indent=2)); tmp.replace(path)
    save()
    for task in tasks:
        clip = task['clip']; folder = a.destination / f'clip{clip:02d}'
        folder.mkdir()
        source, assembly, room = [Path(task[k]).expanduser() for k in ('motion', 'assembly', 'room_glb')]
        row = dict(clip=clip, source=str(source), note=task.get('note', ''), stages=[], complete=False)
        state['results'].append(row); state['active_clip'] = clip; save()
        stages = [
            ('export', 'export_demo_registered_robot_replay.py', [source, assembly, folder / 'replay']),
            ('floor_table', 'audit_demo_robot_room_registration.py', [source, assembly, folder / 'floor_table']),
            ('room_hulls', 'audit_demo_registered_room_hulls.py',
             [source, folder / 'replay/replay_receipt.json', room, folder / 'room_hulls']),
            ('image_alignment', 'audit_demo_robot_image_alignment.py',
             [source, folder / 'image_alignment', '--clip', str(clip)]),
        ]
        for name, script, args in stages:
            state['active_stage'] = name; save()
            with (folder / f'{name}.log').open('w') as log:
                process = subprocess.Popen([sys.executable, str(scripts / script), *map(str, args)],
                                           stdout=log, stderr=subprocess.STDOUT)
                state['child_pid'] = process.pid; save()
                code = process.wait()
            row['stages'].append(dict(name=name, exit_code=code)); state.pop('child_pid', None); save()
            print('STAGE_FINISHED', clip, name, code, flush=True)
            if code:
                row['error'] = f'{name} exited {code}; see {name}.log'
                break
        else:
            row['complete'] = True
        save()
    state.update(complete=all(r['complete'] for r in state['results']), finished=time.time())
    state.pop('active_clip', None); state.pop('active_stage', None); save()
    if not state['complete']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
