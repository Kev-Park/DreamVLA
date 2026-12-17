"""Check output completeness and numeric validity without claiming motion accuracy."""
import json
from pathlib import Path
import torch

root = Path.home() / 'kevin/eval_videos/motion_extraction_20261217'
out = root / 'gem_smoke/results/clip01_first60'
parameters = torch.load(out / 'smpl_params.pt', map_location='cpu', weights_only=True)
report = {'expected_frames': 60, 'arrays': {}, 'accuracy_evaluated': False,
          'checkpoint_unexpected_keys_require_review': True}
for group in ['body_params_incam', 'body_params_global']:
    assert group in parameters, group
    for name, array in parameters[group].items():
        assert torch.isfinite(array).all(), (group, name)
        assert array.shape[0] == 60, (group, name, array.shape)
        report['arrays'][f'{group}.{name}'] = {'shape': list(array.shape),
             'min': float(array.min()), 'max': float(array.max())}
kp = torch.load(out / 'preprocess/vitpose.pt', map_location='cpu', weights_only=True)
assert list(kp.shape) == [60, 17, 3] and torch.isfinite(kp).all()
assert (kp[..., 2] > 0).any()
report['keypoint_confidence_mean'] = float(kp[..., 2].mean())
report['keypoint_positive_confidence_fraction'] = float((kp[..., 2] > 0).float().mean())
report['numeric_validation_passed'] = True
(root / 'gem_smoke/numeric_validation.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
