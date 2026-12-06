"""User-local CUDA compiler components from NVIDIA's versioned redistributions."""
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.request


RELEASE = "12.8.1"
ORIGIN = "https://developer.download.nvidia.com/compute/cuda/redist/"
COMPONENTS = {
    "cuda_cccl": "0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b",
    "cuda_cudart": "8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68",
    "cuda_nvcc": "9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3",
}


def create(destination):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("Captured CUDA toolchain requires Linux x86_64")
    destination = Path(destination).expanduser().absolute()
    destination.mkdir(parents=True, exist_ok=False)
    report = dict(completed=False, release=RELEASE, started=time.time(), components={})
    try:
        manifest_url = ORIGIN + f"redistrib_{RELEASE}.json"
        with urllib.request.urlopen(manifest_url, timeout=60) as response:
            data = response.read()
        (destination / "redistrib.json").write_bytes(data)
        manifest = json.loads(data)
        assert manifest["release_label"] == RELEASE
        for name, expected in COMPONENTS.items():
            entry = manifest[name]["linux-x86_64"]
            assert entry["sha256"] == expected, "NVIDIA component identity changed"
            relative = entry["relative_path"]
            assert relative.startswith(name + "/linux-x86_64/") and ".." not in relative
            archive = destination / (name + ".tar.xz")
            with urllib.request.urlopen(ORIGIN + relative, timeout=120) as response, archive.open("wb") as target:
                shutil.copyfileobj(response, target)
            assert archive.stat().st_size == int(entry["size"])
            with archive.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            assert actual == expected, "CUDA component checksum mismatch"
            extracted = destination / "components" / name
            extracted.mkdir(parents=True)
            with tarfile.open(archive) as bundle:
                bundle.extractall(extracted, filter="data")
            roots = list(extracted.iterdir())
            assert len(roots) == 1 and roots[0].is_dir()
            # Retain each component's complete source layout and license; merge
            # only compiler/runtime directories into the conventional CUDA_HOME.
            for directory in roots[0].iterdir():
                if directory.is_dir():
                    shutil.copytree(directory, destination / directory.name,
                                    dirs_exist_ok=True, symlinks=True)
            archive.unlink()
            report["components"][name] = dict(url=ORIGIN + relative, sha256=actual,
                                              license=manifest[name]["license"])
        version = subprocess.check_output([str(destination / "bin/nvcc"), "--version"], text=True)
        assert "release 12.8" in version
        with tempfile.TemporaryDirectory(prefix="compiler-check-", dir=destination) as temporary:
            source = Path(temporary) / "probe.cu"
            source.write_text("__global__ void probe(float *x) { x[0] += 1.0f; }\n")
            obj = source.with_suffix(".o")
            subprocess.run([str(destination / "bin/nvcc"), "-c", str(source), "-o", str(obj),
                            "-gencode=arch=compute_80,code=sm_80"], check=True, timeout=120)
            assert obj.stat().st_size > 0
        report.update(completed=True, nvcc_version=version, cuda_kernel_compile=True)
    finally:
        report["finished"] = time.time()
        (destination / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    return destination


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, required=True)
    create(parser.parse_args().prefix)
