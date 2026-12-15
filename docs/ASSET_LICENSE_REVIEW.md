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

## Publication decisions still needed

| Files / group | Evidence | Remaining decision |
| --- | --- | --- |
| Kitchen geometry, collected materials and other kitchen textures | `.collect.mapping.json` identifies the original Omniverse `SFG_ProjectScully_Phase2_HQ'sKitchen_V02` bundle and author-local paths | Establish the exact content publisher/asset terms or omit these assets from publication and document an authorized acquisition route. Poly Haven's license covers only the verified maps. |
| Elevator/panel content, task props and derived scene USD | Collection and preparation recipes exist | Record upstream content-specific terms and the source of each derived artifact. General simulator terms alone do not classify every collected asset. |
| Bundled motion/reference payloads | 6,125 tracked `.pkl` files in the audited asset/reference groups; generated references and upstream numeric data are mixed | Confirm generator/input provenance and permission for each pool, or exclude unverified pools from publication. Do not infer dataset rights from the generator's code license. |
| `TrajGen/visualize/joints2smpl/smpl_models/neutral_smpl_mean_params.h5` | Numeric pose/shape means, not a neural-policy checkpoint | Identify its source/license. The official [SMPL model terms](https://smpl.is.tue.mpg.de/modellicense.html) restrict redistribution; no permission is inferred from this file's small size. |
| Modified robot descriptions and derived USD | All 64 STL meshes in the `Sim2Real` G1 tree and all 60 meshes in the HumanoidVerse archive match the identified Unitree source | Record the recipe and provenance for the differing XML/URDF variants and derived USD; retain applicable source notices. |

Official sources checked: [Omniverse licensing](https://docs.omniverse.nvidia.com/usd/latest/common/NVIDIA_Omniverse_License_Agreement.html),
[SONIC model card](https://huggingface.co/nvidia/GEAR-SONIC),
[GR00T model card](https://huggingface.co/nvidia/GR00T-N1.7-3B),
[Cosmos model card](https://huggingface.co/nvidia/Cosmos-Reason2-2B), and the
immutable source licenses above. The source/asset review is complete as an
inventory of findings; these remaining decisions prevent blanket asset clearance.
