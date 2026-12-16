# Drawer/button setup

Use the root [installation guide](../../../docs/ENVIRONMENTS.md) to create the
simulation, GR00T, and conversion environments. Export its workspace paths and
follow [model and asset acquisition](../../../docs/EXTERNAL_ASSETS.md).

## Required asset layout

The configured `DREAMVLA_ASSET_ROOT` contains:

```text
assets/
  sonic_release/model_encoder.onnx
  sonic_release/model_decoder.onnx
  sonic_g1/g1_29dof_with_hand.usd
  sonic_g1/configuration/...
  button_press/source/...
  button_press/source_manifest.json
  button_press/button_panel_visual.usdc
  button_press/dreamvla_button_visual_v1.usda
  button_press/visual_manifest.json
```

`prepare-robot-asset` creates the 29-body + 14-hand robot from the bundled URDF
and meshes. It retains fixed joints, uses a floating base, instanceable geometry,
convex-hull colliders, no self-collision, and task-supplied drive gains.
`prepare-button-asset` builds the panel from the bundled elevator content,
resolves texture paths, and writes its source and visual manifests.
Both commands require the simulation environment and an available GPU.

The drawer cabinet is resolved through `ISAAC_NUCLEUS_DIR` at
`Props/Sektion_Cabinet/sektion_cabinet_instanceable.usd`. Provide network/cache
access to Isaac's asset service. The same asset configuration is used for
training, recording, and evaluation.

## SONIC and reference inputs

Use a matched SONIC encoder/decoder pair. The controller expects encoder input
1762, decoder input 994 including 64 token channels, and 29 decoded body targets.
Supply task-compatible reference banks generated from your own retargeted base
motions. See [reference preparation](../../../docs/REFERENCES.md).

## Dependency checks

Run the check in each appropriate environment:

```bash
"$SIM_PY" -m dreamvla_drawer_button doctor --stage isaac
"$SIM_PY" -m dreamvla_drawer_button doctor --stage reference
"$CONVERT_PY" -m dreamvla_drawer_button doctor --stage data
"$GROOT_PY" -m dreamvla_drawer_button doctor --stage groot
```

The stage checks identify missing packages/files and unresolved LFS pointers.
Continue with the [task workflow](../README.md).
