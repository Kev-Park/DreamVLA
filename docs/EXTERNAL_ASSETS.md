# External assets

The public workflow starts with NVIDIA's default SONIC acquisition process,
documented in the [README](../README.md#get-assets-and-create-training-data).
Users generate reference pools, train residual experts, collect their own
demonstrations/corrections and fine-tune GR00T. Dataset statistics and trained
checkpoint companions are outputs of that workflow, not private files users
must obtain from the authors. Official pretrained GR00T/backbone access remains
a prerequisite for fine-tuning.

The source distribution contains no model weights. Keep downloaded/generated
weights and private datasets outside the checkout. A dependency source revision
identifies code, not the model/data revision. Default public SONIC is the basis
for new training; it does not establish equivalence to historical experiments
that used the private custom encoder.

## Required components

| Component | Required files and identity | Configuration |
| --- | --- | --- |
| Native SONIC (optional) | Public native checkpoint for recipes explicitly using that format; not required by the default ONNX acquisition path | Pick/walk scripts: `--sonic-pt`; see each command's help |
| Released SONIC ONNX | Matched `model_encoder.onnx` and `model_decoder.onnx`; record both hashes and release/license | Pick/walk `--sonic-encoder-onnx` / `--sonic-decoder-onnx` where supported; drawer/button `DREAMVLA_ASSET_ROOT/sonic_release/` |
| Residual expert (generated) | User-trained checkpoint plus environment/agent configuration, SONIC identity, reference pool and calibration | Explicit checkpoint argument of the selected rollout/collection command |
| Fine-tuned GR00T (generated) | User-trained safetensor shards and index, `config.json`, `processor_config.json`, `statistics.json`, `embodiment_id.json`; exact pretrained backbone/processor revision | Explicit GR00T checkpoint argument; backbone access/cache is separate |
| Reference pools (generated) | User-generated motion files and ordered train/evaluation manifests; timing, augmentation and calibration recipe | Explicit reference arguments or `REF_MOTIONS_DIR` |
| Robot and scene assets | G1 URDF/meshes, generated USD and its dependencies; task object meshes/textures and licenses | Backend paths and `DREAMVLA_ASSET_ROOT`; see the task setup guide |
| Legacy motion generation | Original model, normalization data, retargeter assets and their separate environment | Generator-specific configuration; outside the three qualified profiles |

Command argument names differ between workflows. Check the selected entry point's
`--help`; the table does not introduce interchangeable model formats. Drawer/button
asset layout and preparation commands are in
[its setup guide](../contrib/drawer_button/docs/setup.md#required-assets-not-in-this-contribution).
Current runtime versions are in [the environment guide](ENVIRONMENTS.md).

Tracked robot/elevator assets are acquired using Git LFS, not separate browser
downloads. Robot USD and the derived button panel are built by the preparation
commands. The stock drawer cabinet is resolved by Isaac's asset service/cache.
Licenses or gated access for third-party motion/body models cannot be replaced
by a download command; document those prerequisites for the selected generator.

## Release manifest

Publish a versioned manifest alongside each reproducible recipe. Use stable
asset IDs rather than researcher usernames, cluster paths or private checkpoint
directory names. For each asset record:

- Role, task and recipes that consume it.
- Publisher/source URL, immutable revision, acquisition instructions and license.
  Mark private/unavailable assets explicitly; do not imply public access exists.
- Every required filename, byte count and SHA-256, including normalization and
  configuration companions. Record directory membership for reference pools.
- Input/output schema, joint order, units, control rate, token convention and
  expected compatible model identities.
- User-supplied local path/configuration key, and a bounded validation command.

Keep the public manifest separate from each user's local path mapping and
credentials. A missing file, LFS pointer, hash mismatch or incompatible companion
must produce an actionable error rather than a model substitution. Do not list
an invented URL, license or checksum for an asset that has not been inventoried.

For generated assets, also record the generator commit, input asset IDs and
configuration. For data, distinguish raw recordings from converted LeRobot
datasets and record episode/frame counts, filtering, normalization and split
membership. A success-rate result should name both the model and evaluation
manifest, plus the metric definition and runtime recipe.

## Publication checks

Run `python tools/check_release_weights.py` to check the Git index and
`python tools/check_release_weights.py --history` to inspect named objects in
reachable history. These filename checks do not certify the absence of weights
stored under other names. Inspect LFS, dependency repositories and release
archives separately. Removing a tracked file does not remove its historical
objects; publish from a reviewed clean export or separately review a history
rewrite before making this repository public.

Historical `cluster/` study scripts describe machine-specific experiments and
are not portable public recipes. Their checkpoint paths are provenance, not
defaults to copy into a new installation. They need a separate selection and
portability review before inclusion as supported release entry points.
