"""Clear a supported opening with arm windows and the existing finger drives.

The source's acquisition, transport, physical fingers, compensated motor
commands, root, legs, object and scene remain exact. Only arm/waist motion
after opening begins may change. Use the ordinary sparse geometric projection;
do not use a failed rollout as an object target. Fresh native and visual
qualification are mandatory.
"""
import argparse
import copy
import json
from pathlib import Path
import sys
import numpy as np
from .coupled_support_clearance import main as fit
from .refine_measured_release import FixedMotorReleaseProblem
from .reference_diagnostics import digest


class SupportedOpeningArms(FixedMotorReleaseProblem):
    description = __doc__
    keep_motor_commands = True
    compare_seed = True
    window_pass_limit = 3

    def __init__(self, *args):
        super().__init__(*args)
        # During supported release, the wrist is a soft video prior. Keeping
        # its loaded frame hard would make opening through a rim unavoidable.
        self.wrist_weight = 2.
        self.orientation_weight = .2

    def restore_locked_grasp(self, result):
        # Remove numerical bound tolerance; no physical or drive finger edit.
        result[:, 36:] = self.seed[:, 36:]
        return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    bundle = json.loads((a.candidate/'bundle.json').read_text())
    refs = Path(bundle['reference_dir'])
    original = json.loads((refs/'manifest.json').read_text())
    sys.argv = [sys.argv[0], '--references', str(refs), '--seed-worker',
                str(a.candidate), '--output', str(a.output), '--interpolation-only']
    fit(SupportedOpeningArms)
    output_refs = a.output/'references'
    selected = json.loads((output_refs/'manifest.json').read_text())
    name = selected['clips'][0]['clip']
    amended = selected['clips'][0]
    full = copy.deepcopy(original)
    for i, clip in enumerate(full['clips']):
        if clip['clip'] == name:
            full['clips'][i] = amended
        else:
            (output_refs/clip['reference']).symlink_to((refs/clip['reference']).resolve())
    (output_refs/'manifest.json').write_text(json.dumps(full, indent=2))
    bundle['reference_dir'] = str(output_refs.resolve())
    bundle.pop('full_pickup_validation', None)
    (a.output/'bundle.json').write_text(json.dumps(bundle, indent=2))
    report_path = a.output/'states/report.json'
    report = json.loads(report_path.read_text())
    for case in report['cases']:
        paired = refs if case['label'] == 'parent' else output_refs
        case.update(reference_dir=str(paired.resolve()),
                    reference_manifest_sha256=digest(paired/'manifest.json'))
    report_path.write_text(json.dumps(report, indent=2))
    with np.load(refs/next(c['reference'] for c in original['clips'] if c['clip']==name)) as before, np.load(output_refs/amended['reference']) as after:
        for key in ['finger_joint_positions', 'finger_physical_joint_positions',
                    'root_pose_wxyz', 'object_pose_wxyz', 'time']:
            if key in before:
                np.testing.assert_array_equal(before[key], after[key])


if __name__ == '__main__':
    main()
