# Third-Party Notices

First-party AnyFlip code is licensed under **Apache-2.0** ([`LICENSE`](LICENSE)). Modules in [`mimic/`](mimic/) derived from upstream motion-tracking code remain under the **MIT License** (see [`mimic/LICENSE`](mimic/LICENSE) and [`mimic/THIRD_PARTY_NOTICES.md`](mimic/THIRD_PARTY_NOTICES.md)).

## 1. Vendored and Referenced Components

| Component | Path | Upstream / Version | License | Notes |
|---|---|---|---|---|
| General motion tracker (based on BlinkMimic 2) | `mimic/` | github.com/jyl681/blinkmimic2 @ `c6a3f27` | MIT | Refactored from `c6a3f27` with cross-morphology schemas, velocity wheel joints, and mirror support |
| three.js 0.159.0 | `web/vendor/three/` | npm `three@0.159.0` | MIT | Downloaded and verified by `scripts/fetch_web_vendor.sh` |
| MuJoCo JS/WASM 3.16.0 | `web/vendor/mujoco/` | npm `@mujoco/mujoco@3.16.0` | Apache-2.0 | Downloaded and verified by `scripts/fetch_web_vendor.sh` |
| ONNX Runtime Web 1.20.1 | `web/vendor/ort/` | npm `onnxruntime-web@1.20.1` | MIT | Downloaded and verified by `scripts/fetch_web_vendor.sh` |

`web/vendor/` is excluded from `main` via `.gitignore`; exact hashes are recorded in [`web/THIRD_PARTY.md`](web/THIRD_PARTY.md).

## 2. Robot Descriptions (`assets/`)

Each robot asset directory contains strictly `meshes/`, `mjcf/`, and `urdf/`:

| Robot | Directory | Upstream Source | License |
|---|---|---|---|
| `l2w` / `l2` (ZSL-2W / ZSL-2) | `assets/l2w/`, `assets/l2/` | Vendor URDF & STL descriptions (P65Max inertia) | Vendor license |
| `as2w` / `as2` (Unitree As2-W / As2) | `assets/as2w/`, `assets/as2/` | `unitreerobotics/unitree_ros` & `unitree_rl_mjlab` | Upstream |
| `g1` (Unitree G1 29-DoF) | `assets/g1/` | `unitreerobotics/unitree_ros` STL meshes + standalone `assets/g1/mjcf/g1.xml` | Upstream |
| `beni` (Mondo Open-Beni) | `assets/beni/` | `Mondo-Robotics/Open-Beni` (meshes, PBR textures, URDF, MJCF) | MIT |
| `tron1_wf` / `tron1_pf` (LimX TRON 1) | `assets/tron1_wf/`, `assets/tron1_pf/` | `limxdynamics/tron1-robot-description` | Upstream |

## 3. Python Runtime Dependencies (installed via `pyproject.toml` + `uv.lock`)

| Package | License |
|---|---|
| `mjlab` (`>=1.6.1`) | Apache-2.0 (with BSD-3-Clause components) |
| `torch` (`>=2.7.0`) | BSD-3-Clause |
| `warp-lang`, `mujoco`, `mujoco-warp`, `onnx` | Apache-2.0 |
| `onnxruntime` | MIT |
| `casadi` (`>=3.7.2`) | LGPL-3.0-or-later |
| `numpy`, `scipy`, `matplotlib`, `pillow`, `trimesh`, `imageio-ffmpeg` | BSD / MIT / HPND |

## 4. Assets & Bibliography

- Vector favicon: [`web/src/anyflip.svg`](web/src/anyflip.svg). Outside `assets/<robot>/meshes/`, `main` contains no binary blobs.
- Literature references are curated in [`paper/refs.bib`](paper/refs.bib).
