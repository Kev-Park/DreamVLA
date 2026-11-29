"""Fetch assets referenced by the official GVHMR Colab, preserving provenance."""
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path.home() / 'kevin/GVHMR/inputs/checkpoints'
URL = 'https://huggingface.co/camenduru/'
ASSETS = {
    'body_models/smpl/SMPL_NEUTRAL.pkl': 'SMPLer-X/resolve/main/SMPL_NEUTRAL.pkl',
    'body_models/smplx/SMPLX_NEUTRAL.npz': 'SMPLer-X/resolve/main/SMPLX_NEUTRAL.npz',
    'gvhmr/gvhmr_siga24_release.ckpt': 'GVHMR/resolve/main/gvhmr/gvhmr_siga24_release.ckpt',
    'hmr2/epoch=10-step=25000.ckpt': 'GVHMR/resolve/main/hmr2/epoch%3D10-step%3D25000.ckpt',
    'vitpose/vitpose-h-multi-coco.pth': 'GVHMR/resolve/main/vitpose/vitpose-h-multi-coco.pth',
    'yolo/yolov8x.pt': 'GVHMR/resolve/main/yolo/yolov8x.pt',
}


def main():
    receipts = []
    for relative, remote in ASSETS.items():
        target = ROOT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            print('Downloading', relative, flush=True)
            temporary = target.with_suffix(target.suffix + '.partial')
            with urllib.request.urlopen(URL + remote, timeout=120) as response, temporary.open('wb') as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            temporary.replace(target)
        sha = hashlib.sha256()
        with target.open('rb') as stream:
            while chunk := stream.read(1024 * 1024):
                sha.update(chunk)
        receipts.append(dict(path=relative, url=URL+remote, bytes=target.stat().st_size, sha256=sha.hexdigest()))
        print('Ready', relative, target.stat().st_size, flush=True)
        (ROOT/'demo_download_receipts.json').write_text(json.dumps(receipts, indent=2))


if __name__ == '__main__':
    main()
