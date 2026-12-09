"""Small regression checks for the articulation/cache distinction."""
import tempfile
from pathlib import Path
import numpy as np
import torch
from demo_playback_deformation import validate_deformation


class CurvedModel:
    other_default_pose = None

    def __call__(self, body_pose, betas, global_orient, transl):
        result = transl.clone()
        result[:, 0] += torch.sin(body_pose[:, 0])
        return result[:, None, :]


def run():
    model = CurvedModel()
    t = np.array([0., .5, 1.])
    q = {c+'_'+k: np.zeros((3, 3), np.float32) for c in ['incam', 'global']
         for k in ['body_pose', 'other_pose', 'global_orient', 'transl', 'betas']}
    for c in ['incam', 'global']:
        q[c+'_body_pose'][:, 0] = np.array([0, np.pi/2, np.pi])
    posed = model(**{k: torch.tensor(q['incam_'+k]) for k in
                    ['body_pose', 'betas', 'global_orient', 'transl']}).numpy().astype(float)
    base = posed[[0, -1]]
    linear = (1-t[:, None, None])*base[0] + t[:, None, None]*base[1]
    offsets = posed-linear
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        np.savez(root/'human_parameters.npz', **{k: v[[0, -1]] for k, v in q.items()})
        def save():
            np.savez(root/'parametric_transition.npz', fractions=t, source_frames=[0, 1], **q)
        save()
        result = validate_deformation(root, root, 1, t, offsets, base, model)
        assert result['maximum_linear_cache_offset_m'] > .9
        assert result['maximum_corrective_displacement_m'] < 1e-7
        for kind in ['excess_correction', 'bad_endpoint', 'legacy']:
            candidate = offsets.copy()
            if kind == 'excess_correction':
                candidate[1, 0, 1] += .021
            elif kind == 'bad_endpoint':
                q['incam_body_pose'][0, 0] = .1
                save()
            else:
                (root/'parametric_transition.npz').unlink()
            try:
                validate_deformation(root, root, 1, t, candidate, base, model)
            except ValueError:
                pass
            else:
                raise AssertionError('Accepted invalid case: '+kind)
    print('PASS: articulation accepted; excessive correction, changed endpoint and legacy excess rejected')


if __name__ == '__main__':
    run()
