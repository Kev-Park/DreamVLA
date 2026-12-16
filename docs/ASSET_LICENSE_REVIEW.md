# Asset licenses

The root [LICENSE](../LICENSE) applies to project code under its terms, including
its noncommercial research/evaluation restriction. Third-party code, models,
scenes, and datasets retain their respective licenses.

| Component | Source / terms |
| --- | --- |
| Isaac Lab-derived code | Existing BSD-3-Clause headers and [license](../contrib/drawer_button/LICENSES/IsaacLab-BSD-3-Clause.txt) |
| OmniControl-derived code | [OmniControl](https://github.com/neu-3dvi/OmniControl), [MIT notice](../LICENSES/OmniControl-MIT.txt) |
| PyTorch3D-derived utilities | [Retained license](../TrajGen/utils/PYTORCH3D_LICENSE) |
| Unitree G1 descriptions/meshes | [Unitree ROS](https://github.com/unitreerobotics/unitree_ros), [BSD-3-Clause notice](../LICENSES/Unitree-BSD-3-Clause.txt); project variants retain applicable notices |
| SONIC and Isaac-GR00T | Apache-2.0 source; pretrained models have separate NVIDIA model terms |
| Public SONIC / GR00T / Cosmos weights | Obtain from the official model repositories under their access/model licenses |
| Three kitchen EXR maps | Poly Haven CC0; source/credits in [asset setup](EXTERNAL_ASSETS.md#robot-and-scene-assets) |
| Other kitchen, elevator, and prop content | Collection manifests identify source paths; content-specific redistribution terms are not established by the project code license |
| Optional SMPL mean initialization | File from OmniControl's joints-to-SMPL tools; retained with its source notice |
| SMPL body models and third-party human-motion datasets | Obtain separately under the original provider's terms |

The bundled numeric mean-initialization file is not the SMPL body model.
Motion-reference PKL pools and policy weights are not distributed.

See [third-party notices](../THIRD_PARTY_NOTICES.md) for attribution. Before
redistributing scene content, establish the applicable content-specific terms;
installation or a general simulator license does not license unrelated assets.
