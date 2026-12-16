# Asset and license review

Reviewed 2026-12-15. This records source evidence and publication decisions; it
does not assert that unidentified assets have permission to be redistributed.

## Confirmed source and terms

* **Project source:** the root `LICENSE` permits distribution subject to its
  conditions and limits use to noncommercial research/evaluation. Describe the
  release accordingly, rather than as unrestricted commercial/OSI software.
* **Isaac Lab-derived source:** existing BSD-3-Clause headers and the retained
  license must accompany copied code. Keep upstream file notices.
* **OmniControl-derived source:** `TrajGen/README.md` identifies OmniControl.
  The official [MIT license](https://github.com/neu-3dvi/OmniControl/blob/76336a6e78f074f3ba7059643414b91a1eced9f2/LICENSE)
  is now retained in `LICENSES/OmniControl-MIT.txt`. At that immutable revision,
  42 of 108 local Python files match the upstream Git blobs after newline
  normalization, including `diffusion/nn.py` and `model/cmdm.py`. Other files
  contain project changes or additional code; they are not asserted identical.
  This source license does not cover HumanML/SMPL datasets or pretrained models.
* **Unitree robot source:** the robot README identifies Unitree G1. The official
  [BSD-3-Clause license](https://github.com/unitreerobotics/unitree_ros/blob/42af0795621533717003885bdcbe1c88266a1ce4/LICENSE)
  is retained in `LICENSES/Unitree-BSD-3-Clause.txt`. A full comparison of the
  `Sim2Real` G1 tree matches 71 of 91 robot XML/URDF/STL files, including every
  one of its 64 STL meshes. The remaining 20 XML/URDF files contain project
  changes or use different historical variants; derived USD is a separate asset.
  All 60 files inside the tracked HumanoidVerse G1 `meshes.zip` also match the
  reviewed Unitree mesh bytes. Preserve this license alongside that archive.
* **PyTorch3D-derived utilities:** retain `TrajGen/utils/PYTORCH3D_LICENSE`.
* **Public SONIC, GR00T and Cosmos models:** obtain separately from their official
  repositories. Their model cards identify the NVIDIA Open Model License;
  Cosmos also requires acceptance of access conditions. No model weights are
  part of the intended source release. See [external assets](EXTERNAL_ASSETS.md).
* **Three kitchen EXR maps:** exact Poly Haven files, pinned hashes and CC0
  attribution are documented in the acquisition helper and external-assets guide.

## Asset inventory and owner decisions (2026-12-16)

| Files / group | Evidence | Remaining decision |
| --- | --- | --- |
| Kitchen geometry, collected materials and other kitchen textures | `.collect.mapping.json` identifies the original Omniverse `SFG_ProjectScully_Phase2_HQ'sKitchen_V02` bundle and author-local paths | Owner approved bundling scene assets on 2026-12-16. Include via Git LFS; the exact source terms remain unverified. Poly Haven's license covers only the verified maps. |
| Elevator/panel content, task props and derived scene USD | Collection and preparation recipes exist | Owner approved bundling scene assets; retain existing provenance and notices. This decision does not establish additional third-party permissions. |
| Bundled motion/reference payloads | 6,125 motion `.pkl` files under `TrajGen/sample` removed from the current Git index; existing local copies preserved | Excluded from the intended public source. Generate your own references; private research history is unchanged. |
| `TrajGen/visualize/joints2smpl/smpl_models/neutral_smpl_mean_params.h5` | 4,848-byte initialization data used by `fit_seq.py`; byte-identical to the reviewed OmniControl file (Git blob `e36e4fd9bbd4759bfd56bb80c0e62541c7a227d3`) | Retain in the repository as requested, with the OmniControl notice. This does not bundle the separately acquired SMPL body model or establish additional rights to it. |
| Modified robot descriptions and derived USD | All 64 STL meshes in the `Sim2Real` G1 tree and all 60 meshes in the HumanoidVerse archive match the identified Unitree source | Record the recipe and provenance for the differing XML/URDF variants and derived USD; retain applicable source notices. |

Official sources checked: [Omniverse licensing](https://docs.omniverse.nvidia.com/usd/latest/common/NVIDIA_Omniverse_License_Agreement.html),
[SONIC model card](https://huggingface.co/nvidia/GEAR-SONIC),
[GR00T model card](https://huggingface.co/nvidia/GR00T-N1.7-3B),
[Cosmos model card](https://huggingface.co/nvidia/Cosmos-Reason2-2B), and the
immutable source licenses above. The source/asset review is complete as an
inventory of findings; owner approval to include scenes is recorded above; this inventory does not certify unidentified third-party rights.

Kitchen material warnings are accepted as-is by the owner (2026-12-16). No shader repair is planned or applied. All existing scene payloads under `Training/assets` are included, excluding OS metadata/cache files. USD layers, HDR/EXR maps and other existing LFS formats use Git LFS. The lightweight Python wheel is not a full simulator-asset distribution; use the Git checkout and `git lfs pull`.
