# Third-party components

The project license does not replace the licenses or access terms of dependencies,
models, datasets or assets. Preserve their original notices when distributing
modified copies. See [the asset review](docs/ASSET_LICENSE_REVIEW.md) for unresolved
provenance; inclusion in this list is not blanket redistribution clearance.

| Component | Location / source | Notice |
| --- | --- | --- |
| Isaac Lab | `Training/source/isaaclab*`, derived task/controller code | Existing file copyright/SPDX headers; [BSD-3-Clause text](contrib/drawer_button/LICENSES/IsaacLab-BSD-3-Clause.txt) |
| OmniControl | Adapted motion-generation code under `TrajGen`; [upstream](https://github.com/neu-3dvi/OmniControl) | [MIT license](LICENSES/OmniControl-MIT.txt), copyright Yiming Xie |
| PyTorch3D | Derived utilities under `TrajGen/utils` | [Retained upstream license](TrajGen/utils/PYTORCH3D_LICENSE) |
| Unitree G1 | Robot descriptions and meshes under `Sim2Real/resources/robots/g1_description`; [upstream](https://github.com/unitreerobotics/unitree_ros) | [BSD-3-Clause license](LICENSES/Unitree-BSD-3-Clause.txt); all 64 STL meshes match the reviewed source, while some robot descriptions are modified |
| SONIC | Separately acquired [GR00T Whole-Body Control](https://github.com/NVlabs/GR00T-WholeBodyControl) dependency | Apache-2.0 source; model weights have separate NVIDIA Open Model License terms |
| Isaac-GR00T | Separately acquired [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) dependency | Apache-2.0 source; GR00T and Cosmos model terms are separate |
| Poly Haven textures | Three separately downloaded original kitchen EXR maps | [CC0](https://polyhaven.com/license); credits and exact acquisition hashes in [external assets](docs/EXTERNAL_ASSETS.md#original-kitchen-texture-acquisition) |

Isaac Sim, Omniverse content, SMPL/body-model data and upstream motion datasets
retain their respective terms. Installing the software or downloading an asset
does not transfer permission to redistribute unrelated third-party content.
