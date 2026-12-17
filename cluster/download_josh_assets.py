"""Record and verify the NVIDIA-distributed VIMO mirror and official DECO weights."""
import hashlib
import json
from pathlib import Path
import requests
import tarfile
import shutil
from huggingface_hub import hf_hub_download

root = Path.home() / 'kevin'
dest = root / 'motion_extractors/JOSH/data/checkpoints'
dest.mkdir(parents=True, exist_ok=True)
revision = 'e3151603e8c1be4e7e5ccc950f2603bcb4f7aa63'
name = 'checkpoint/GEM-SMPL/inputs/checkpoints/vimo/vimo_checkpoint.pth.tar'
repo = 'nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL'
p = Path(hf_hub_download(repo, name, repo_type='dataset', revision=revision,
                        local_dir=root / 'models/motion_josh', token=False))
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()
sha = digest(p)
assert sha == '197c333255dced98f48b67c0c2f6c630a5d1fe246fa9131f95aa4f15fb4080e0'
link = dest / 'vimo_checkpoint.pth.tar'
if not link.exists(): link.symlink_to(p)
assert link.resolve() == p.resolve()
url = 'https://keeper.mpdl.mpg.de/f/6f2e2258558f46ceb269/?dl=1'
deco = dest / 'deco_best.pth'
if not deco.exists():
    temporary = deco.with_suffix('.partial')
    with requests.get(url, stream=True, timeout=(20, 60)) as response:
        response.raise_for_status()
        assert 'text/html' not in response.headers.get('Content-Type', '')
        with temporary.open('wb') as f:
            for block in response.iter_content(1024 * 1024): f.write(block)
    assert temporary.stat().st_size > 1000000
    temporary.rename(deco)
with deco.open('rb') as f:
    is_archive = f.read(2) == b'\x1f\x8b'
if is_archive:
    archive = dest / 'deco_release_original.tar.gz'
    assert not archive.exists(), archive
    deco.rename(archive)
    # Extract only the named regular file to an explicit destination.
    with tarfile.open(archive, 'r|gz') as bundle:
        for member in bundle:
            if member.name == 'Release_Checkpoint/deco_best.pth':
                assert member.isfile()
                with bundle.extractfile(member) as source, deco.open('wb') as output:
                    shutil.copyfileobj(source, output, 1024 * 1024)
                break
        else:
            raise RuntimeError('DECO checkpoint missing from official archive')
receipt = {'vimo': {'repository': repo, 'revision': revision, 'file': name,
                   'sha256': sha, 'original_drive_download_failed': True,
                   'original_drive_hash_independently_verified': False},
           'deco': {'url': url, 'sha256': digest(deco), 'bytes': deco.stat().st_size}}
(root / 'eval_videos/motion_extraction_20261217/setup/josh_assets.json').write_text(json.dumps(receipt, indent=2))
print('JOSH_ASSETS_VERIFIED', flush=True)
