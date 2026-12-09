"""Measure skin displacement from posed geometry, not endpoint interpolation.

The legacy surface cache stores offsets from linearly interpolated endpoint
vertices. For articulated archives, reconstruct the authoritative posed surface
before measuring the same 20 mm corrective-displacement limit.
"""
from pathlib import Path
import numpy as np


def validate_deformation(source, folder, frame, times, offsets, base, model):
    import torch
    source, folder = Path(source), Path(folder)
    times = np.asarray(times)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or times[0] != 0 or times[-1] != 1 or np.any(np.diff(times) <= 0)):
        raise ValueError('Invalid playback timeline')
    if offsets.shape != (len(times), *base.shape[1:]) or not np.isfinite(offsets).all():
        raise ValueError('Invalid playback offsets')
    linear = (1-times[:, None, None])*base[0] + times[:, None, None]*base[1]
    pose_path = folder/'parametric_transition.npz'
    if not pose_path.exists():
        residual = offsets
        representation = 'legacy linear endpoint surface'
    else:
        with np.load(pose_path) as q, np.load(source/'human_parameters.npz') as h:
            keys = {c+'_'+k for c in ['incam', 'global'] for k in
                    ['body_pose', 'other_pose', 'global_orient', 'transl', 'betas']}
            if set(q.files) != keys | {'source_frames', 'fractions'}:
                raise ValueError('Unknown parametric pose schema')
            if not np.array_equal(q['source_frames'], [frame-1, frame]) or not np.array_equal(q['fractions'], times):
                raise ValueError('Parametric timeline mismatch')
            for key in keys:
                if (q[key].shape != (len(times), *h[key].shape[1:])
                        or not np.isfinite(q[key]).all()
                        or not np.array_equal(q[key][[0, -1]], h[key][frame-1:frame+1])):
                    raise ValueError('Invalid parametric field: '+key)
            posed = []
            previous = model.other_default_pose
            try:
                with torch.no_grad():
                    for start in range(0, len(times), 4):
                        selected = slice(start, start+4)
                        model.other_default_pose = torch.tensor(q['incam_other_pose'][selected])
                        posed.append(model(**{k: torch.tensor(q['incam_'+k][selected])
                            for k in ['body_pose', 'betas', 'global_orient', 'transl']}).numpy().astype(float))
            finally:
                model.other_default_pose = previous
        posed = np.concatenate(posed)
        if not np.allclose(posed[[0, -1]], base, rtol=0, atol=1e-6):
            raise ValueError('Parametric surface endpoints disagree')
        posed[0], posed[-1] = base[0], base[1]
        residual = linear + offsets - posed
        representation = 'parametric poses plus corrective displacement'
    maximum = float(np.linalg.norm(residual, axis=-1).max())
    if not np.isfinite(residual).all() or maximum > .02:
        raise ValueError(f'Corrective surface displacement exceeds 20 mm: {maximum}')
    return dict(representation=representation, maximum_corrective_displacement_m=maximum,
                maximum_linear_cache_offset_m=float(np.linalg.norm(offsets, axis=-1).max()),
                corrective_limit_m=.02)
