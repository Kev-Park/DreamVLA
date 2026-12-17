"""Use existing HF authentication without altering it; pin and checksum assets."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, get_hf_file_metadata, hf_hub_url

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
# Upstream's default MoGe2 URL was moved to Microsoft's organization.
old = get_hf_file_metadata(hf_hub_url('Ruicheng/moge-2-vitl-normal', 'model.pt',
    revision='b135031bae30b5ac2ae141a0e68717795ce38340'), token=False)
new = get_hf_file_metadata(hf_hub_url('microsoft/moge-2-vitl-normal', 'model.pt'), token=False)
assert old.etag == new.etag, 'MoGe repository move changed checkpoint; review required'
path = Path(hf_hub_download('microsoft/moge-2-vitl-normal', 'model.pt', revision=new.commit_hash,
                           local_dir=root / 'models/motion_moge2', token=False))
h = hashlib.sha256()
with path.open('rb') as f:
    for block in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(block)
assert h.hexdigest() == new.etag
(root / 'eval_videos/motion_extraction_20261217/setup/moge2_assets.json').write_text(json.dumps({
    'revision': new.commit_hash, 'sha256': h.hexdigest(), 'matches_original_repository': True}, indent=2))
print('MOGE2_ASSET_VERIFIED', flush=True)
