"""Bounded hierarchical kinematic refinement and legacy AnyTO studies."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from .spec import POLICY, decision, digest, load


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def worker(spec_path, output, mode):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if json.loads(spec_path.read_text()).get('schema_version') == 2:
        from .kinematic import execute
        return execute(spec_path, output, mode)
    import numpy as np
    from .runtime import upstream, make_problem, audit
    spec = load(spec_path)
    report = dict(schema_version=1, name=spec['name'], stage=mode,
                  status='running', numerical_solve=False, trajectory_validated=False,
                  executable=False, accepted=False, specification_sha256=digest(spec_path),
                  policy=POLICY, process=dict(pid=os.getpid(), affinity=sorted(os.sched_getaffinity(0))),
                  pending_gates=['source_video', 'support', 'grasp', 'dynamics', 'controller_playback'])
    save(output/'report.json', report); started = time.monotonic()
    try:
        anyto, commit = upstream(); report['anyto_commit'] = commit
        problem = make_problem(spec, output)
        report.update(preflight=problem['preflight'], input_sha256=problem['hashes'])
        save(output/'resolved_spec.json', spec); save(output/'report.json', report)
        if mode == 'refine':
            collision_weight = 400. * spec['adjustments'].get('collision_priority_scale', 1.)
            report['solver_settings'] = dict(w_track=1., w_smooth=10., w_col=collision_weight,
                anchor_base_weight=1e5, hard_collision_constraints=False)
            report['baseline_metrics'] = audit(problem, problem['Q'])
            save(output/'report.json', report)
            Q, stats = anyto.refine_trajectory_mj(problem['opt'], problem['Q'],
                margin=0., check_pairs=problem['pairs'], fixed_v_mask=problem['fixed'],
                pin_points=problem['pins'], w_track=1., w_smooth=10., w_col=collision_weight,
                max_iters=POLICY['refine_iterations'], tol_pen=POLICY['penetration_tolerance_m'])
            report['solver'] = stats
            report['metrics'] = audit(problem, Q)
            assert report['metrics']['locked_coordinate_error'] < 1e-9
            values = problem['values'].copy(); result = values['qpos'].copy()
            for old, new, width in problem['mapping']:
                result[:, old:old+width] = Q[:, new:new+width]
            values['qpos'] = result; values['joint_positions'] = result[:, 7:]
            values.pop('body_positions', None)
            np.savez(output/'g1_motion.npz', **values)
            np.savez(output/'object_motion.npz', **problem['objects'])
            source = Path(spec['source']); metadata = (source/'g1_motion.npz').resolve().parent
            for name in ('scene.xml','human_parameters.npz','scene_parameters.json','retarget_receipt.json','hand_model.json','environment','contact_targets.json'):
                origin = source/name if (source/name).exists() else metadata/name
                if origin.exists(): (output/name).symlink_to(origin.resolve(), target_is_directory=origin.is_dir())
            save(output/'motion_adaptation_receipt.json', dict(candidate_only=True, accepted=False,
                input_sha256=problem['hashes'], source=spec['source'], backend='AnyTO geometric refiner',
                scene_geometry_unchanged=True, object_motion_unchanged=True, root_unchanged=True,
                output_motion_sha256=digest(output/'g1_motion.npz'),
                limitations=['Kinematic candidate only; numerical dynamics solve has not run.',
                             'Dense source, support, grasp, dynamics and paired visual review required.']))
        for path, expected in problem['hashes'].items():
            assert digest(path) == expected, 'Input changed during run: '+path
        report['status'] = 'complete'
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
    report['elapsed_seconds'] = time.monotonic()-started
    report['next_action'] = decision(report)
    save(output/'report.json', report)
    return 0 if report['status'] == 'complete' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--stage', choices=('preflight','verify','refine','combined'), default='preflight')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(); args.output = args.output.expanduser().resolve()
    if args.stage == 'combined':
        from .combined import execute
        return execute(args.spec, args.output)
    if args.worker: return worker(args.spec, args.output, args.stage)
    if json.loads(args.spec.read_text()).get('schema_version') == 2:
        from .kinematic import resolve
        spec = resolve(args.spec)
    else:
        if args.stage == 'verify':
            parser.error('verify requires a version 2 motion specification')
        spec = load(args.spec)
    args.output.mkdir(parents=True, exist_ok=False)
    # One ledger per study folder. Failed attempts count; no automatic retries.
    ledger = args.output.parent/'attempts.jsonl'
    prior = [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    count = sum(r['name']==spec['name'] and r['stage']==args.stage for r in prior)
    if count >= POLICY['max_attempts_per_family']:
        save(args.output/'report.json', dict(status='held',accepted=False,error='Attempt budget exhausted; review specification/evidence before continuing'))
        return 2
    entry = dict(name=spec['name'],stage=args.stage,output=str(args.output),spec_sha256=digest(args.spec),
                 utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    with ledger.open('a') as stream: stream.write(json.dumps(entry)+'\n')
    command = [sys.executable,'-m','cluster.motion_pipeline.run',str(args.spec.resolve()),str(args.output),'--stage',args.stage,'--worker']
    with (args.output/'worker.log').open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        save(args.output/'process.json',dict(controller_pid=os.getpid(),worker_pid=process.pid,command=command,started=entry['utc']))
        try: code = process.wait(timeout=POLICY['wall_seconds'])
        except subprocess.TimeoutExpired:
            process.terminate()
            try: code = process.wait(timeout=10)
            except subprocess.TimeoutExpired: process.kill(); code = process.wait()
            code = 124
    p = args.output/'report.json'; report = json.loads(p.read_text()) if p.exists() else {}
    if code:
        report.update(status='failed', accepted=False, error=report.get('error', f'Worker terminated with exit {code}'),exit_code=code)
        report['next_action']=decision(report);save(p,report)
    save(args.output/'terminal.json',dict(exit_code=code,controller_pid=os.getpid(),worker_pid=process.pid))
    print(json.dumps(dict(output=str(args.output),status=report.get('status'),next_action=report.get('next_action'))))
    return code


if __name__ == '__main__': raise SystemExit(main())
