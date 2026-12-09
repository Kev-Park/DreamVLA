"""Fetch the three original kitchen EXR maps from Poly Haven, verifying exact bytes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import urllib.request


TEXTURES = (
    ("beige_wall_001", "nor_gl", 1801287,
     "88b033c16c27233ad303f271d35d92d66ecb878e3db14846c896858ffedd2401"),
    ("laminate_floor_03", "nor_gl", 1019023,
     "c82379e79cca2f1b4135f1350de2d1f5002911a9c3416a798aff7114f69c98a8"),
    ("laminate_floor_03", "rough", 378453,
     "087d84436f22e8aba1f038c710282fdba67826364c0f1970c9c333416122b824"),
)
TEXTURE_DIRECTORY = Path("home1/gr/isaaclab-sparky/assets/HQ Kitchen/SubUSDs/textures")


def verify(path, size, sha256):
    return (path.is_file() and path.stat().st_size == size
            and hashlib.sha256(path.read_bytes()).hexdigest() == sha256)


def acquire(output_root):
    directory = output_root.expanduser().resolve() / TEXTURE_DIRECTORY
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for asset, channel, size, sha256 in TEXTURES:
        name = f"{asset}_{channel}_1k.exr"
        path = directory / name
        url = f"https://dl.polyhaven.org/file/ph-assets/Textures/exr/1k/{asset}/{name}"
        reused = path.exists()
        if reused:
            if not verify(path, size, sha256):
                raise RuntimeError(f"Existing texture differs from the original; refusing to overwrite: {path}")
        else:
            fd, temporary = tempfile.mkstemp(prefix=name + ".", suffix=".part", dir=directory)
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "DreamVLA asset acquisition"})
                with os.fdopen(fd, "wb") as target, urllib.request.urlopen(request, timeout=60) as source:
                    total = 0
                    while block := source.read(64 * 1024):
                        total += len(block)
                        if total > size:
                            raise RuntimeError(f"Texture exceeds expected size: {name}")
                        target.write(block)
                if not verify(Path(temporary), size, sha256):
                    raise RuntimeError(f"Texture size/SHA-256 mismatch: {name}")
                # Publish without replacing a file another process may have created.
                try:
                    os.link(temporary, path)
                except FileExistsError:
                    if not verify(path, size, sha256):
                        raise RuntimeError(f"Destination changed during acquisition: {path}")
            finally:
                Path(temporary).unlink(missing_ok=True)
        rows.append(dict(path=str(path), url=url, bytes=size, sha256=sha256, reused=reused))
    return dict(completed=True, publisher="Poly Haven", license="CC0",
                license_url="https://polyhaven.com/license", files=rows,
                scope="Three original kitchen maps only; other scene dependencies remain separate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path,
                        default=Path(__file__).resolve().parents[1] /
                        "Training/assets/HQ Kitchen/Collected_kitchen_flat",
                        help="Collected kitchen directory; defaults to the checkout's authored scene")
    args = parser.parse_args()
    print(json.dumps(acquire(args.output_root), indent=2))


if __name__ == "__main__":
    main()
