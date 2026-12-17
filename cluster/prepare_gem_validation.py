"""Fetch the published GEM checkpoint and reuse existing licensed body assets."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import hf_hub_download

root = Path.home() / 'kevin'
source = root / 'motion_extractors/GEM'
revision = '66b2c550b4b6a8d2e0ccd85263c172bc4330995a'
expected = '1d15cbe2864d6de61a75e83fdbfe83bec3c7b183eee3d3dcdbd9107e4456454a'
links = []
for name in ['coco_aug_dict.pth', 'smplx2smpl_sparse.pt', 'smplx_verts437.pt',
             'smpl_coco17_J_regressor.pt', 'smpl_neutral_J_regressor.pt']:
    target = root / 'GVHMR/hmr4d/utils/body_model' / name
    link = source / 'gem/utils/body_model' / name
    assert target.is_file(), target
    if not link.exists():
        link.symlink_to(target)
    assert link.resolve() == target.resolve(), link
    links.append({'link': str(link), 'target': str(target),
                  'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
for name in ['body_models', 'vitpose', 'hmr2', 'yolo']:
    target = root / 'GVHMR/inputs/checkpoints' / name
    assert target.is_dir(), target
    link = source / 'inputs/checkpoints' / name
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        link.symlink_to(target, target_is_directory=True)
    assert link.resolve() == target.resolve(), link
    links.append({'link': str(link), 'target': str(target)})
path = Path(hf_hub_download('nvidia/GEM-X', 'gem_smpl.ckpt', revision=revision,
                          token=False, local_dir=root / 'models/motion_gem'))
digest = hashlib.sha256()
with path.open('rb') as f:
    for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
        digest.update(block)
assert digest.hexdigest() == expected, 'Checkpoint hash mismatch'
receipt = root / 'eval_videos/motion_extraction_20261217/setup/gem_assets.json'
receipt.write_text(json.dumps({'checkpoint': str(path), 'revision': revision,
                              'sha256': digest.hexdigest(), 'bytes': path.stat().st_size,
                              'reused_assets': links}, indent=2))
print('GEM_ASSETS_VERIFIED', receipt, flush=True)
