"""Use existing HF authentication without altering it; pin and checksum assets."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

root = Path.home() / 'kevin'
repo = 'facebook/sam-3d-body-dinov3'
revision = '11aaa346c7204874a1cbafe3d39a979080b2c55a'
records = []
files = HfApi().list_repo_files(repo, revision=revision)
for name in files:
    if not (name.endswith(('.ckpt', '.pt', '.yaml', '.json'))): continue
    path = Path(hf_hub_download(repo, name, revision=revision,
                               local_dir=root / 'models/motion_sam3d_body'))
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(block)
    records.append({'name': name, 'bytes': path.stat().st_size, 'sha256': h.hexdigest()})
    print('VERIFIED', name, path.stat().st_size, flush=True)
(root / 'eval_videos/motion_extraction_20261217/setup/sam3d_assets.json').write_text(
    json.dumps({'repository': repo, 'revision': revision, 'files': records}, indent=2))
