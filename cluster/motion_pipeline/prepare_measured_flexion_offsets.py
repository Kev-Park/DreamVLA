"""Test local independent digit-drive changes around measured SDK contacts.

Keep a demonstrated successful approach and body trajectory intact. Search
both flexion coordinates and both signs around the observed offending digit,
only near its unsafe contact interval. Unlike a contact-patch reacquisition
bank, this does not move either wrist or change the acquired grasp geometry.
Every proposal remains unqualified until materialized and independently replayed.
"""
import argparse
import copy
import json
from pathlib import Path
import subprocess

import numpy as np

from .prepare_native_contact_command_bank import smooth, bounded_local_offset
from .reference_diagnostics import digest


def earliest_fault(chains, clock, limit=.003, cluster_gap=.2):
    """Attribute the first violation before chasing a deeper downstream fault."""
    firsts = {name: np.flatnonzero(values > limit) for name, values in chains.items()}
    firsts = {name: ids for name, ids in firsts.items() if len(ids)}
    assert firsts, 'No native digit penetration to repair'
    selected = min(firsts, key=lambda name: (clock[firsts[name][0]], name))
    ids = firsts[selected]
    breaks = np.flatnonzero(np.diff(clock[ids]) > cluster_gap)
    stop = int(breaks[0]) + 1 if len(breaks) else len(ids)
    return selected, float(clock[ids[0]]), float(clock[ids[stop-1]])


def main(fine=False, earliest=False):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['probe', 'audit', 'output']:
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--clip', required=True)
    p.add_argument('--case-data', required=True)
    a = p.parse_args()
    raw = json.loads((a.probe / 'report.json').read_text())
    assert raw['complete'] and not raw['disabled_colliders']
    case, = [v for v in raw['cases'] if v['clip'] == a.clip and v['data'] == a.case_data]
    source = a.probe / a.case_data
    assert digest(source) == case['data_sha256']
    audit = json.loads(a.audit.read_text())
    assert audit['task_motion_screen_passed'] and audit['raw_data_sha256'] == digest(source)
    assets = Path(raw['assets_path'])
    assert digest(assets) == raw['assets_sha256']
    bundle = json.loads(assets.read_text())
    refs = Path(bundle['reference_dir'])
    manifest = json.loads((refs / 'manifest.json').read_text())
    assert digest(refs / 'manifest.json') == raw['reference_manifest_sha256']
    clip = next(v for v in manifest['clips'] if v['clip'] == a.clip)
    reference = refs / clip['reference']
    assert digest(reference) == clip['reference_sha256'] == case['reference_sha256']
    with np.load(reference) as z:
        t = z['time'].copy()
        base = z['finger_joint_positions'].copy()
        names = z['finger_joint_names'].tolist()
    with np.load(source) as z:
        clock = z['time'].copy()
        depth = np.maximum(0., -z['native_contact_min_separation'])
    chains = {}
    for j, name in enumerate(raw['robot_contact_filter_bodies']):
        if '_hand_' not in name:
            continue
        side, suffix = name.split('_hand_')
        if side not in clip['active_hands']:
            continue
        digit = side + '_hand_' + suffix.split('_')[0]
        chains[digit] = np.maximum(chains.get(digit, np.zeros(len(clock))), depth[:, j])
    if earliest:
        selected, first, last = earliest_fault(chains, clock)
    else:
        selected = max(chains, key=lambda k: chains[k].max())
    columns = [j for j, name in enumerate(names) if str(name).startswith(selected + '_')][-2:]
    assert len(columns) == 2
    unsafe = chains[selected] > .003
    assert unsafe.any(), 'No native digit penetration to repair'
    if not earliest:
        first, last = clock[np.flatnonzero(unsafe)[[0, -1]]]
    # Start after the retained clean grasp when the fault is in carry; for an
    # acquisition fault, retain the original approach up to the local window.
    anchor = float(clip.get('retained_native_grasp', {}).get('anchor_time_s', 0.))
    onset = max(anchor if first > anchor else 0., float(first) - .5)
    end = min(float(t[-1]), float(last) + .5)
    assert end - onset > .5
    weight = smooth((t - onset) / .35) * (1. - smooth((t - (end - .35)) / .35))
    limits = raw['finger_target_limits_rad']
    np.testing.assert_array_equal(names, limits['names'])
    lower, upper = np.array(limits['lower']), np.array(limits['upper'])
    levels = [-.01, -.005, 0., .005, .01] if fine else [-.12, -.06, 0., .06, .12]
    step = .0025 if fine else .025
    grid = [(x, y) for x in levels for y in levels]
    grid.extend([(-step, 0.), (step, 0.), (0., -step), (0., step), (-step, step), (step, -step)])
    baseline_slot = int(case['env_id']) // len(manifest['clips'])
    grid.insert(baseline_slot, (0., 0.))
    assert len(grid) == 32
    a.output.mkdir(parents=True, exist_ok=False)
    bank = a.output / 'motor_references'
    bank.mkdir()
    profiles, records = [], []
    for i, delta in enumerate(grid):
        values = base.copy()
        for column, amount in zip(columns, delta):
            values = bounded_local_offset(values, [column], [float(np.sign(amount))], abs(amount), weight, lower, upper)
        np.testing.assert_array_equal(values[t <= onset], base[t <= onset])
        np.testing.assert_array_equal(values[t >= end], base[t >= end])
        rest = [j for j in range(14) if j not in columns]
        np.testing.assert_array_equal(values[:, rest], base[:, rest])
        if delta == (0., 0.):
            path = reference.resolve()
        else:
            path = bank / f'variant{i}.npz'
            np.savez(path, time=t, finger_joint_positions=values, finger_joint_names=np.array(names))
        spec = dict(path=str(path.resolve()), sha256=digest(path), label=f'local_flexion_{delta[0]}_{delta[1]}')
        profile = copy.deepcopy(case['profile'])
        assert not any(profile.get(k, 0.) for k in ['diagnostic_body_feedback_gain', 'diagnostic_preload_scale'])
        assert profile.get('playback_rate', 1.) == 1.
        profile.update(label=spec['label'], parameters=[0.] * 8, finger_reference_variants={a.clip: spec})
        profiles.append(profile)
        records.append(dict(profile=i, offsets_rad=list(delta), reference=spec))
    bundle['pickup_probe'] = dict(profiles=profiles, search_rounds=1)
    bundle.pop('full_pickup_validation', None)
    (a.output / 'bundle.json').write_text(json.dumps(bundle, indent=2))
    evidence = dict(method=__doc__, source_native_path=str(source.resolve()), source_native_sha256=digest(source),
                    source_audit_path=str(a.audit.resolve()), source_audit_sha256=digest(a.audit),
                    source_reference_sha256=digest(reference), source_native_report_sha256=digest(a.probe / 'report.json'),
                    selected_digit=selected, selected_joint_names=[names[j] for j in columns],
                    first_unsafe_s=float(first), last_unsafe_s=float(last), onset_s=onset, end_s=end,
                    baseline_original_slot=baseline_slot, variants=records,
                    diagnostic_resolution='fine' if fine else 'coarse',
                    contact_selection='Earliest violating digit and first temporal cluster' if earliest else 'Deepest digit across complete trace',
                    coordinate_levels_rad=levels, isolated_step_rad=step,
                    body_object_clock_physical_finger_prior_and_native_actuation_unchanged=True,
                    requires_materialization_and_fresh_zero_residual_replay=True,
                    generator_sha256=digest(Path(__file__)),
                    generator_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip())
    (a.output / 'report.json').write_text(json.dumps(dict(complete=True, accepted=False, training_gate_passed=False, evidence=evidence), indent=2))
    print('MEASURED_LOCAL_FLEXION_BANK', a.clip, selected, onset, end, flush=True)


if __name__ == '__main__':
    main()
