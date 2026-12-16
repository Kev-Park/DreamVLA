"""Bounded native-Windows collection of a running paired review, without relaunching it."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from .review import build

HOST = 'sastrygrp-dvij@bluesclues.ist.berkeley.edu'
SSH = r'C:\Windows\System32\OpenSSH\ssh.exe'
SCP = r'C:\Windows\System32\OpenSSH\scp.exe'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--round', default='01', choices=('01','02','03'))
    parser.add_argument('--candidate-render', default='candidate_review_v2', choices=('candidate_review_v2','candidate_review_v3','candidate_review_v4'))
    args = parser.parse_args()
    folder = args.destination.resolve()
    remote = 'kevin/eval_videos/'+folder.name
    status = dict(complete=False, started=time.time(), downloaded=[])
    receipt = folder/('collection_status.json' if args.round=='01' else 'collection_status_'+args.round+'.json')
    render_dirs = {'parent':'parent_review_v2', 'candidate':args.candidate_render}

    def save():
        temporary = receipt.with_suffix('.tmp')
        temporary.write_text(json.dumps(status, indent=2))
        temporary.replace(receipt)

    def fetch(source, target):
        temporary = target.with_suffix(target.suffix+'.partial')
        subprocess.run([SCP, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                        HOST+':'+source, str(temporary)], check=True, timeout=300)
        temporary.replace(target)
        status['downloaded'].append(str(target)); save()

    save()
    try:
        deadline = time.monotonic()+2700
        completed = set()
        while len(completed)<2 and time.monotonic()<deadline:
            script = ('import json\nfrom pathlib import Path\n'
                      f'b=Path.home()/{remote!r}\n'
                      'result={}\n'
                      f'for mode, directory in {render_dirs!r}.items():\n'
                      " p=b/directory/'manifest.json'\n"
                      " result[mode]=json.loads(p.read_text()) if p.exists() else {}\n"
                      'print(json.dumps(result))\n')
            for attempt in range(5):
                try:
                    response = subprocess.run([SSH,'-o','BatchMode=yes','-o','ConnectTimeout=15',
                        '-o','ConnectionAttempts=1',HOST,'python3 -'], input=script,
                        capture_output=True,text=True,timeout=30)
                    if response.returncode == 0:
                        states=json.loads(response.stdout); break
                    if response.returncode != 255:
                        raise RuntimeError('Remote query failed: '+response.stderr[-1000:])
                except subprocess.TimeoutExpired:
                    pass
                if attempt == 4:
                    raise RuntimeError('Five SSH checks failed; user connection troubleshooting required. No further attempts.')
                time.sleep(2**(attempt+1))
            status['remote']=states;save()
            for mode, state in states.items():
                if state.get('error'):
                    raise RuntimeError(mode+' render failed: '+state['error'])
                if state.get('complete') and mode not in completed:
                    fetch(remote+'/'+render_dirs[mode]+'/manifest.json',folder/(mode+'_render_manifest_'+args.round+'.json'))
                    for clip in ('03','05'):
                        destination=folder/f'clip{clip}_refine_{args.round}'
                        destination.mkdir(exist_ok=True)
                        fetch(remote+'/'+render_dirs[mode]+f'/clip{clip}/comparison.mp4',
                              destination/(mode+'_comparison.mp4'))
                    completed.add(mode);build(folder)
            if len(completed)<2:time.sleep(30)
        if len(completed)<2:raise TimeoutError('Review collection deadline reached; no jobs restarted.')
        status['complete']=True
    except Exception as exc:
        status['error']=str(exc)
    status['finished']=time.time();save();build(folder)


if __name__ == '__main__':main()
