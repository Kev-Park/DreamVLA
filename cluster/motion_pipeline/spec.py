"""Small data-only agent interface. Acceptance tolerances are not adjustment knobs."""
import hashlib
import json
from pathlib import Path

POLICY = {
    'schema_version': 1, 'max_attempts_per_family': 3,
    'wall_seconds': 900, 'refine_iterations': 12,
    'penetration_tolerance_m': 1e-6, 'joint_limit_tolerance_rad': 1e-6,
    'sampling_hz': 120, 'max_reference_joint_change_rad': 0.35,
    'require_source_comparison': True, 'require_support_audit': True,
    'require_grasp_audit': True, 'require_dynamics_audit': True,
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    path = Path(path).resolve()
    value = json.loads(path.read_text())
    required = {'schema_version', 'name', 'source', 'robot_root', 'object_body',
                'evidence', 'adjustments', 'anchors', 'semantics'}
    if set(value) != required or value['schema_version'] != 1:
        raise ValueError('Unsupported or incomplete specification keys')
    adj = value['adjustments']
    if set(adj) - {'root_translation_m', 'editable_joint_prefixes', 'initial_guess', 'collision_priority_scale'} or not {'root_translation_m', 'editable_joint_prefixes', 'initial_guess'} <= set(adj):
        raise ValueError('Only documented adjustment fields may be edited')
    scale = adj.get('collision_priority_scale', 1.)
    if not isinstance(scale, (int, float)) or not 1 <= scale <= 1000:
        raise ValueError('Collision priority scale must be between 1 and 1000; acceptance tolerances remain fixed')
    if adj['root_translation_m'] != [0, 0, 0]:
        raise ValueError('Root relocation requires a separately evidenced placement candidate')
    if adj['initial_guess'] != 'source':
        raise ValueError('Unverified initial guess')
    if not adj['editable_joint_prefixes'] or any(not isinstance(x, str) or not x for x in adj['editable_joint_prefixes']):
        raise ValueError('Explicit joint prefixes required')
    if not value['semantics'] or not value['evidence']:
        raise ValueError('Source evidence and semantic requirements are mandatory')
    value['source'] = str(Path(value['source']).expanduser().resolve())
    for item in value['evidence']:
        if set(item) != {'path', 'role'}:
            raise ValueError('Evidence requires path and role')
        item['path'] = str(Path(item['path']).expanduser().resolve())
    for anchor in value['anchors']:
        if set(anchor) != {'body', 'mode', 'local_points', 'frame', 'cue'}:
            raise ValueError('Unknown anchor field')
        if anchor['mode'] not in ('initial_pose', 'object_relative'):
            raise ValueError('Unknown anchor mode')
        if anchor['mode'] == 'object_relative' and not anchor['cue']:
            raise ValueError('Object contact requires source contact evidence')
        if anchor['cue']:
            anchor['cue'] = str(Path(anchor['cue']).expanduser().resolve())
    return value


def decision(report):
    """Classify failure without changing constraints or claiming infeasibility proofs."""
    if report.get('error'):
        return 'integration_failure: inspect evidence before another solve'
    if not report.get('preflight', {}).get('passed', False):
        return 'preflight_failure: fix model/specification inconsistency'
    metrics = report.get('metrics')
    if metrics is None:
        return 'ready_for_bounded_refinement; no trajectory acceptance'
    if metrics['maximum_penetration_m'] > POLICY['penetration_tolerance_m']:
        return 'collision_failure: inspect worst pair/time and reachability; do not relax coverage'
    if metrics.get('maximum_joint_limit_violation_rad', 0.) > POLICY['joint_limit_tolerance_rad']:
        return 'joint_limit_failure: reject candidate'
    if metrics['maximum_anchor_error_m'] > .002:
        return 'contact_failure: review grasp/placement hypothesis rather than smoothing'
    if metrics['maximum_joint_change_rad'] > POLICY['max_reference_joint_change_rad']:
        return 'fidelity_failure: inspect source evidence before allowing larger edits'
    return 'geometric_candidate_only: source, support, grasp, dynamics and playback gates remain'
