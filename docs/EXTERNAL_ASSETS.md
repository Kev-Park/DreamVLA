# External assets

See [third-party notices](../THIRD_PARTY_NOTICES.md) and the
[asset/license review](ASSET_LICENSE_REVIEW.md) before publishing bundled assets.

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

## GR00T base and backbone acquisition

The pinned GR00T implementation uses `nvidia/Cosmos-Reason2-2B` as its
vision-language backbone. This is part of GR00T, not an additional task policy.
Downloading the GR00T base checkpoint alone does not populate the separate
backbone cache. New users must accept/request the model's terms at
[its Hugging Face page](https://huggingface.co/nvidia/Cosmos-Reason2-2B) and
authenticate their own account if the files are not already cached:

```bash
"$DREAMVLA_WORKSPACE/envs/groot/bin/hf" auth login
"$DREAMVLA_WORKSPACE/envs/groot/bin/python" tools/acquire_public_groot.py \
  --output /new/public-model-download
```

The helper honors standard Hugging Face authentication and records resolved
model revisions without recording credentials. Keep `HF_HOME` consistent between
download and training. Use `--anonymous` only to test anonymous acquisition.
On 2026-12-06, anonymous acquisition of `nvidia/GR00T-N1.7-3B` succeeded;
Cosmos file acquisition returned HTTP 401 in the empty audit cache. Runtime
qualification therefore uses the existing, previously acquired Cosmos snapshot
`9ce19a195e423419c349abfc86fd07178b230561`. That cache-assisted test does not
certify a fresh authenticated download or access rights for a different user.

The full workflow requires a Git checkout, including Git LFS assets and the
backend source trees. The lightweight wheel/sdist packages alone do not contain
the complete simulator workspace or `tools/setup.py`.

## Required components

| Component | Required files and identity | Configuration |
| --- | --- | --- |
| Native SONIC (optional) | Public native checkpoint for recipes explicitly using that format; not required by the default ONNX acquisition path | Pick/walk scripts: `--sonic-pt`; see each command's help |
| Released SONIC ONNX | Matched `model_encoder.onnx` and `model_decoder.onnx`; record both hashes and release/license | Pick/walk `--sonic-encoder-onnx` / `--sonic-decoder-onnx` where supported; drawer/button `DREAMVLA_ASSET_ROOT/sonic_release/` |
| Residual expert (generated) | User-trained checkpoint plus environment/agent configuration, SONIC identity, reference pool and calibration | Explicit checkpoint argument of the selected rollout/collection command |
| Fine-tuned GR00T (generated) | User-trained safetensor shards and index, `config.json`, and the complete processor/statistics/embodiment companions produced by the selected workflow; preserve native exports' `processor/` directory. Legacy root-level `statistics.json` layouts are not interchangeable with native processor exports. Record the exact pretrained backbone/processor revision | Explicit GR00T checkpoint argument; backbone access/cache is separate |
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
The pick/walk HDF5 converter also builds SONIC's Pinocchio robot model. Materialize
`gear_sonic/data/robot_model/model_data/g1/**` with Git LFS in the pinned SONIC
checkout, as shown in the README. Downloading SONIC policy weights does not fetch
these meshes. A remaining LFS pointer can otherwise reach the mesh loader and
fail with an STL storage-representation error.
Licenses or gated access for third-party motion/body models cannot be replaced
by a download command; document those prerequisites for the selected generator.

## Original kitchen texture acquisition

The kitchen's committed `.collect.mapping.json` records these maps as inputs
from the Omniverse `SFG_ProjectScully_Phase2_HQ'sKitchen_V02` bundle, later
collected into the flattened scene. That establishes the recorded bundle path;
it does not identify who originally downloaded the textures or when.

The current payloads match the original 1K EXR files published by Poly Haven:
[Beige Wall 001](https://polyhaven.com/a/beige_wall_001) and
[Laminate Floor 03](https://polyhaven.com/a/laminate_floor_03).
Poly Haven lists these assets under [CC0](https://polyhaven.com/license).
The wall asset credits Dimitrios Savva and Rico Cilliers; the floor asset
credits Charlotte Baglioni and Dario Barresi.

```bash
python tools/acquire_kitchen_textures.py
```

The standard-library helper downloads the three maps into the flattened scene's
existing authored texture paths. It verifies their pinned SHA-256 and size,
reuses matching files and refuses to overwrite differing files. No account or
API key is needed. The EXR payloads are now bundled via Git LFS (owner decision 2026-12-16).
The acquisition helper remains available for verification or restoration. On 2026-12-09, an empty-directory download produced all three files
(3,198,763 bytes), byte-identical to the existing local copies. This restores
these three maps only; other material/dependency findings remain separate.

## Tested download rehearsal

On 2026-12-06, acquisition was rerun on a Linux GPU host using the existing
simulation environment, an empty Hugging Face cache and new asset checkouts.
No GPU or Isaac process was started. No Hugging Face token was supplied and no
license/authentication prompt blocked SONIC; the Hub printed an optional-token
rate-limit warning. GitHub access used the host's existing Git configuration.

| Acquired files | Payload bytes | Observed download time |
| --- | ---: | ---: |
| Default SONIC pair, observation config and planner | 864,956,526 | 9.69 s |
| `Training/assets` | 252,409,019 | Combined Git LFS: 25.09 s |
| `Sim2Real/resources` | 58,600,945 | Included above |
| Legacy G1 robot assets under `Training/HumanoidVerse` | 234,355,673 | Included above |
| SONIC G1 robot-model LFS files (additional check, 2026-12-09) | 52,642,960 | 8.01 s |

The original 2026-12-06 rehearsal took 63.4 seconds including source acquisition and hashes:
367 files / 1,410,322,163 bytes. All 60 acquired LFS files matched their pointer
SHA-256 IDs, no unresolved pointers remained, and all six robot/button source
files required by preparation were present. Transfer times depend on network
and cache state. Payload sizes exclude Git metadata and duplicate download/LFS
caches, so allow additional disk space.

The additional 2026-12-09 check fetched 65 SONIC robot-model LFS files and
verified every payload against its committed pointer's SHA-256 and size. It
followed a real pick/walk converter failure caused by unresolved STL pointers;
the README now includes that dependency checkout's LFS acquisition command.
This download is additional to the original rehearsal's 367 files.

Use the commands in the [README](../README.md#get-assets-and-create-training-data).
They use the pinned SONIC downloader, which creates the `policy/release` and
`planner/target_vel/V2` layout consumed by the scripts. The planner alone was
773,952,989 bytes in this test. It is included in the default download; use the
upstream `--no-planner` option only for a workflow that does not require it.

The tested model snapshot was `6733128a3d8a523b1418b06bca3cdf61c8b0987f`.
Exact file hashes, source revisions and dependency versions are recorded in
[the validation manifest](asset-download-validation.json). The pinned downloader
uses the model repository's default revision, so a later invocation may acquire
updated weights. To reacquire the exact tested ONNX files, use the same official
Python download API as the upstream downloader:

```bash
"$DREAMVLA_WORKSPACE/envs/simulation/bin/python" - <<'PYTHON'
import os
from pathlib import Path
from huggingface_hub import hf_hub_download

root = Path(os.environ["DREAMVLA_SONIC_REPO"]) / "gear_sonic_deploy"
revision = "6733128a3d8a523b1418b06bca3cdf61c8b0987f"
files = {
    "model_encoder.onnx": "policy/release",
    "model_decoder.onnx": "policy/release",
    "observation_config.yaml": "policy/release",
    "planner_sonic.onnx": "planner/target_vel/V2",
}
for filename, directory in files.items():
    hf_hub_download("nvidia/GEAR-SONIC", filename, revision=revision,
                    local_dir=root / directory)
PYTHON
```

The exact-revision API follow-up passed and all four hashes matched; it reused
only the isolated test's Hub cache. An optional `hf download` CLI trial retrieved
files but exited nonzero with `click.exceptions.Exit: 0` during CLI shutdown in
the existing runtime. The upstream downloader and Python API both exited cleanly;
use those tested commands rather than treating the CLI trial as qualified.

Use a normal clone, or a complete shallow fetch, for the Git LFS step. An initial
blobless partial-clone attempt triggered repeated per-object Git fetches with
Git LFS 3.0.2 and was stopped before the corrected successful rehearsal.

For a separate repeatable acquisition audit, with the simulation interpreter:

```bash
python tools/validate_asset_downloads.py --prefix /new/asset-download-audit \
  --revision FULL_DREAMVLA_COMMIT_SHA
```

The destination must not exist. This downloads fresh copies, records commands,
timings and file hashes, and exits nonzero on a failed stage or unresolved LFS
pointer. It does not run the USD preparation commands, resolve the cabinet
through Isaac, download separately licensed motion-generation assets, acquire
GR00T's base model, or establish task performance. Those remain distinct checks.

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

## Bundled scene and optional fitting data

The repository includes scene assets under `Training/assets` and robot resources;
run the README's `git lfs pull` command after cloning. Scene inclusion was
approved by the owner on 2026-12-16; existing third-party notices still apply.
Kitchen material warnings are accepted as-is, with no shader change.

Motion PKL pools are excluded from the current tracked tree. Generate your own
references; removing them from tracking preserved existing local research files. Before pulling this removal into an existing research checkout,
move any tracked motion pools you need outside that checkout: a normal `git pull`
will remove formerly tracked files there.

`TrajGen/visualize/joints2smpl/smpl_models/neutral_smpl_mean_params.h5` is
bundled in the Git checkout. The optional `fit_seq.py` uses its 72 pose and
10 shape means to initialize first-frame SMPL fitting. It is byte-identical to
[OmniControl's file](https://github.com/neu-3dvi/OmniControl/blob/76336a6e78f074f3ba7059643414b91a1eced9f2/visualize/joints2smpl/smpl_models/neutral_smpl_mean_params.h5)
(Git blob `e36e4fd9bbd4759bfd56bb80c0e62541c7a227d3`); retain the upstream
MIT notice. It is not a policy checkpoint or the SMPL body model. The optional
fitter still needs separately acquired body-model/prior inputs under their terms;
the small means file alone does not make that legacy workflow self-contained.
