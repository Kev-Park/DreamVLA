# DreamVLA

DreamVLA turns generated humanoid motions into reference-conditioned SONIC
residual experts, robot demonstrations, and GR00T policies. The maintained
checkout contains pick, walk-and-pick, drawer, and standing-button work.

## Install and recreate environments

Start with [the environment guide](docs/ENVIRONMENTS.md). The installation goal
is one setup operation for the complete workflow, with compatible runtimes
managed together. From a clean checkout on a supported Linux GPU host with
`uv` installed:

```bash
python tools/setup.py create --prefix /new/dreamvla-workspace
```

This requires the full Git checkout and prepares all three captured software
profiles, pinned dependency checkouts and a user-local CUDA compiler toolchain.
It has not yet been qualified as a complete fresh-machine release:
licensed assets/model provisioning and legacy motion-generation profiles remain
separate requirements. Use `plan` instead of `create` to inspect it first.

For source development only, the lightweight distribution installs both
contributions and their existing import names:

```bash
python -m pip install --no-deps -e .
python -m dreamvla --help
python -m dreamvla env list
python -m dreamvla task list
python -m dreamvla task describe walk_pick
```

That command installs project source only. It does not install Isaac, Torch,
models, external assets, or all workflow dependencies. Create the appropriate
Linux runtime from its captured profile before running scientific workloads:

| Profile | Python | Torch | Purpose |
| --- | --- | --- | --- |
| `simulation` | 3.12 | 2.11.0 + CUDA 12.8 | Isaac Sim 6.2, RL, collection, evaluation, rendering and reference utilities |
| `groot` | 3.10 | 2.7.1 + CUDA 12.8 | GR00T inference server and fine-tuning |
| `conversion` | 3.12 | 2.6.0 CPU | LeRobot export and dataset conversion |

Before installation, the bootstrap supports the same environment commands:

```bash
python tools/environment.py list
python tools/environment.py plan simulation --prefix /path/to/new/simulation \
    --sonic-source /path/to/pinned/GR00T-WholeBodyControl
```

Use `create` instead of `plan` to execute the displayed workflow on a reviewed
Linux x86_64 host. Existing environments and dependency checkouts are never
replaced. Review the source revisions, storage and account resource usage first.
The profiles are captures of working installations, not evidence that a fresh
reconstruction or a performance reproduction has passed.

## Get assets and create training data

Use NVIDIA's default released SONIC weights. DreamVLA does not distribute the
private encoder or trained residual/GR00T policies used in historical experiments.
Users generate their references, train residual experts, collect demonstrations
and DAgger corrections, and fine-tune GR00T on their own data. Dataset conversion
and training produce the associated statistics and checkpoint companions.
GR00T fine-tuning still requires the official pretrained base model and its
backbone access; a trained DreamVLA GR00T policy is not a prerequisite.
Accept/request [Cosmos access](https://huggingface.co/nvidia/Cosmos-Reason2-2B)
with your own Hugging Face account before acquiring GR00T's prerequisites:

```bash
"/path/to/dreamvla-workspace/envs/groot/bin/hf" auth login
"/path/to/dreamvla-workspace/envs/groot/bin/python" tools/acquire_public_groot.py \
  --output /path/to/new/public-models
```

Use `/path/to/new/public-models/base` as the pretrained base-model argument.
The backbone is acquired into the standard Hugging Face cache; use the same
account/cache for training and serving. This is the public acquisition path.
Existing model files may be reused for validation without downloading them again.

After the setup above, set these paths to your workspace and checkout. Run the
following in a Linux shell from the DreamVLA repository root:

```bash
export DREAMVLA_ROOT="$PWD"
export DREAMVLA_WORKSPACE=/path/to/dreamvla-workspace
export DREAMVLA_SONIC_REPO="$DREAMVLA_WORKSPACE/sources/sonic"
export DREAMVLA_GROOT_REPO="$DREAMVLA_WORKSPACE/sources/groot"
export DREAMVLA_ASSET_ROOT=/path/to/dreamvla-assets
export CUDA_HOME="$DREAMVLA_WORKSPACE/toolchains/cuda-12.8.1"
export PATH="$CUDA_HOME/bin:$PATH"

# Resolve tracked robot/scene assets (requires Git LFS installed).
git lfs install --local
git lfs pull --include="Training/assets/**,Sim2Real/resources/**,Training/HumanoidVerse/humanoidverse/data/robots/**"

# The pick/walk converter builds SONIC's robot model, whose meshes also use LFS.
git -C "$DREAMVLA_SONIC_REPO" lfs pull \
  --include="gear_sonic/data/robot_model/model_data/g1/**"

# Restore the original kitchen maps from Poly Haven (3.20 MB, SHA-256 checked).
python tools/acquire_kitchen_textures.py

# Download the default matched SONIC ONNX pair and planner.
"$DREAMVLA_WORKSPACE/envs/simulation/bin/python" \
  "$DREAMVLA_SONIC_REPO/download_from_hf.py" \
  --output-dir "$DREAMVLA_SONIC_REPO/gear_sonic_deploy"
```

This uses [NVIDIA's standard download process](https://nvlabs.github.io/GR00T-WholeBodyControl/getting_started/download_models.html),
with the downloader from our pinned source checkout. It retrieves public model
files from Hugging Face; retain their license and record their hashes with your
experiment. Do not select a different model variant midway through a recipe.

Drawer/button expects the same downloaded pair under its external asset root:

```bash
mkdir -p "$DREAMVLA_ASSET_ROOT"
ln -s "$DREAMVLA_SONIC_REPO/gear_sonic_deploy/policy/release" \
  "$DREAMVLA_ASSET_ROOT/sonic_release"

"$DREAMVLA_WORKSPACE/envs/simulation/bin/python" -m dreamvla_drawer_button \
  prepare-robot-asset --device cuda:0
"$DREAMVLA_WORKSPACE/envs/simulation/bin/python" -m dreamvla_drawer_button \
  prepare-button-asset --source "$DREAMVLA_ROOT/Training/assets/Collected_ElevatorLobby" \
  --source-commit "$(git rev-parse HEAD)" --build
```

Use a new asset directory; preparation refuses existing outputs. Run the USD
preparation commands on an allocated GPU host. Isaac resolves the stock drawer
cabinet through its configured asset service/cache, which needs network access
on first use. Reference generation may require separately licensed motion/body
models; their access requirements remain specific to the selected generator.
See [external assets](docs/EXTERNAL_ASSETS.md) and the
[task setup guide](contrib/drawer_button/docs/setup.md) for details.

These commands acquire/prepare assets; they do not certify an end-to-end training
run or reproduce private-checkpoint results with the public SONIC model.
The SONIC and Git LFS downloads were rerun into empty destinations on 2026-12-06:
367 files / 1.41 GB, with all acquired LFS objects hash-verified. See the
[tested acquisition procedure](docs/EXTERNAL_ASSETS.md#tested-download-rehearsal)
for timings, versions, exact model hashes and remaining untested steps.

## Code organization

| Location | Responsibility |
| --- | --- |
| `src/dreamvla` | Common CLI, task-family interfaces, source discovery and environment profiles |
| `Training/source/isaaclab_tasks` | Current custom Isaac tasks, shared motion library and reset functions |
| `Training/scripts/reinforcement_learning/rsl_rl/vla_sonic` | Pick/walk SONIC and GR00T adapters; installed as `vla_sonic` |
| `contrib/drawer_button/dreamvla_drawer_button` | Drawer/button workflow; installed as `dreamvla_drawer_button` |
| `TrajGen` | Human motion generation, kinematic references and retargeting tooling |
| `cluster` | Cluster launchers, study controllers and migration diagnostics |
| `checks` | Lightweight release-package and environment-contract tests |

The common distribution packages existing modules in place. It does not merge
different observation/action schemas, training recipes, success predicates or
DAgger intervention semantics. Full backend extraction from the vendored Isaac
Lab tree is a later step. See [the packaging boundaries](docs/PACKAGING.md).
See [the project structure](docs/PROJECT_STRUCTURE.md) for task ownership,
shared infrastructure, and the boundary between scripts and Kit extensions.

## Workflows and validation

- Pick/walk entry points remain under `Training/scripts/reinforcement_learning/rsl_rl`.
- Drawer/button commands are available through `dreamvla drawer-button --help`
  and the compatible `dreamvla-tasks` entry point. See the
  [task workflow](contrib/drawer_button/README.md) and its experiment limitations.
- [Isaac 6.2 migration evidence](ISAAC62_MIGRATION.md) distinguishes interface,
  runtime and scientific performance checks. Historical statements in that
  dated record must not be interpreted as current performance qualification.
- [Adroit execution](cluster/adroit/README.md) has separate container and
  scheduler requirements; the bare RHEL host is not a supported wheel target.

Task configuration, trained weights, preprocessing statistics, reference bank,
reset seeds and metric definition must match before comparing success rates.
The public package itself does not include the external datasets or weights.

**Public release policy:** the repository and release packages will ship
without model weights, including the custom SONIC encoder. Private weights
used for compatibility/reproduction tests are temporary external fixtures.
Installation must document required checkpoints and companion files and check
their availability; it must not silently substitute another encoder or model.
See [release boundaries](docs/PACKAGING.md#weight-free-public-release).
See [external assets](docs/EXTERNAL_ASSETS.md) for required companions,
configuration and the release-manifest format.

## Development

Install `build` and `pytest` in a lightweight tooling environment, then run:

```bash
python -m pytest checks -q
python -m build --wheel --no-isolation
```

The checks build/install the wheel into a temporary lightweight environment;
they do not launch Isaac, train models, download dependencies or use GPUs.
The separate task-level and migration suites still apply to runtime changes.

## Attribution and licenses

DreamVLA builds on DreamControl, Isaac Lab, NVIDIA SONIC/GR00T Whole-Body
Control, and Isaac-GR00T. Original notices and licenses remain applicable.
See [LICENSE](LICENSE), the [drawer/button attribution](contrib/drawer_button/NOTICE.md),
and the [historical DreamControl documentation](docs/DREAMCONTROL_LEGACY.md).
Simulator, model-weight, dataset and external asset access terms are separate.
