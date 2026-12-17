"""Prepare original GVHMR body joints for Holosoma's SMPL-X loader.

This is format conversion only, not a new IK solver. Full-clip retargeting must
use Holosoma; no old robot corrections or AnyTO iterates enter this conversion.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


JOINTS = ['Pelvis', 'L_Hip', 'R_Hip', 'Spine1', 'L_Knee', 'R_Knee',
          'Spine2', 'L_Ankle', 'R_Ankle', 'Spine3', 'L_Foot', 'R_Foot',
          'Neck', 'L_Collar', 'R_Collar', 'Head', 'L_Shoulder', 'R_Shoulder',
          'L_Elbow', 'R_Elbow', 'L_Wrist', 'R_Wrist']
Y_TO_Z = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])


def convert(joints, fps, height):
    joints = np.asarray(joints, dtype=np.float64)
    if joints.ndim != 3 or joints.shape[1:] != (24, 3) or len(joints) < 2:
        raise ValueError('Expected original global_joints_smpl24 [T,24,3]')
    if not np.isfinite(joints).all() or not np.isfinite(height) or height <= 0:
        raise ValueError('Invalid joint data or documented human height')
    if not np.isclose(fps, 30., rtol=0., atol=1e-8):
        raise ValueError('This comparison requires 30Hz inputs; no silent resampling')
    return joints[:, :22] @ Y_TO_Z.T


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Original GVHMR clip folder')
    parser.add_argument('output', type=Path, help='New clip NPZ for Holosoma')
    parser.add_argument('--height-m', type=float, required=True)
    parser.add_argument('--height-provenance', required=True,
                        help='Measured or body-model estimate, including source')
    args = parser.parse_args()
    source = args.source.expanduser()
    path = source/'human_parameters.npz'
    receipt_path = source/'human_receipt.json'
    receipt = json.loads(receipt_path.read_text())
    if receipt.get('global_axes') != 'GVHMR Y-up':
        raise ValueError('Expected original GVHMR extraction receipt')
    data = np.load(path, allow_pickle=False)
    fps = float(data['fps'])
    result = convert(data['global_joints_smpl24'], fps, args.height_m)
    if len(result) != receipt['frames']:
        raise ValueError('Frame count differs from extraction receipt')
    output = args.output.expanduser()
    if output.suffix != '.npz':
        raise ValueError('Output must use .npz suffix')
    audit = output.with_suffix('.receipt.json')
    if output.exists() or audit.exists():
        raise FileExistsError('Preserve existing conversion artifacts')
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, global_joint_positions=result, height=args.height_m,
             fps=fps, time=np.arange(len(result))/fps,
             joint_names=np.array(JOINTS))
    audit.write_text(json.dumps(dict(
        backend='holosoma', stage='input_conversion_only', retargeted=False,
        source_sha256={str(p.resolve()):digest(p) for p in (path,receipt_path)},
        output_sha256=digest(output), frames=len(result), fps=fps,
        joint_names=JOINTS, rotation_Y_up_to_Z_up=Y_TO_Z.tolist(),
        translation=[0.,0.,0.], scale=1., human_height_m=args.height_m,
        height_provenance=args.height_provenance,
        hands_recovered=False, temporal_filtering=False,
        limitations=['Holosoma subsequently normalizes floor and scales to robot height; record its transform before scene replay.',
                     'This body-only input does not constrain fingers or moving-object contacts.',
                     'MHR outputs require a separately validated mapping; do not treat them as SMPL joint order.']), indent=2))


if __name__ == '__main__':
    main()
