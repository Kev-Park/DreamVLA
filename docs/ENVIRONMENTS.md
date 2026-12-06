# Recreating DreamVLA environments

The root `dreamvla` distribution installs the common CLI, `vla_sonic`, and
`dreamvla_drawer_button`. Simulation, model inference/training, and data export
use different underlying environments because their pinned Torch/NumPy/LeRobot
requirements conflict. They are managed as one installation, rather than
requiring users to assemble the profiles separately. Putting the captured
versions into one Python interpreter is unsupported.

## One setup for the workflow

The public installation requirement is a single setup that equips a user for
all supported workflows. The code-only editable install is a developer command,
not the complete release installation.

```bash
python tools/setup.py plan --prefix /new/dreamvla-workspace
python tools/setup.py create --prefix /new/dreamvla-workspace
```

The setup clones dedicated SONIC/GR00T source checkouts at the recorded commits,
then creates simulation, GR00T and conversion runtimes sequentially. It sets up
all captured profiles without asking the user to choose one. Existing
environments/checkouts are untouched. Failed setup retains an explicit partial
receipt at `PREFIX/dreamvla_workspace.json` and does not report completion.
Installation is Linux-only and subject to the host requirements below.
Commit source changes before installation.

Use the installed project CLI from any managed runtime to dispatch commands:

```bash
/new/dreamvla-workspace/envs/simulation/bin/python -m dreamvla setup run \
    --prefix /new/dreamvla-workspace groot -- -m dreamvla --help
```

Dispatch selects the appropriate interpreter and exports dependency source
paths. GR00T dispatch also exports the managed CUDA compiler's `CUDA_HOME` and
`bin` path. Existing scientific scripts keep their arguments and recipes.
Pass `--asset-root /path/to/assets` during setup to record an existing asset
root for dispatched commands.

**Qualification still required:** this command orchestrates the captured
software, not a verified end-to-end fresh installation. Package locks require
clean-host testing. Assets, model/statistics/reference manifests and legacy
OmniControl/retargeting profile capture must be integrated before the full
release can claim that setup provides everything. Model/data licenses and
required credentials must be handled explicitly. No missing component should
be silently replaced with a different model, controller or dependency stack.

## Captured profiles

`src/dreamvla/environments/profiles.json` records the installed distribution
versions and external source revisions captured on 2026-11-28. The adjacent
lock files contain exact package versions, immutable Git commit references, and
the original direct wheel URLs where relevant. No workstation paths are used
in these files. Each profile has a distinct lock and Python minor version.

- **simulation:** Python 3.12, Isaac Sim 6.2.0.0, Torch 2.11.0+cu128,
  RSL-RL 3.0.1, current patched Isaac Lab packages and CPU JAX reference utilities.
- **groot:** Python 3.10, Torch 2.7.1+cu128, NumPy 1.26.4, the matching
  FlashAttention wheel, and the pinned Isaac-GR00T fork. TensorRT is not added
  by the common installer when absent from the captured installation.
- **conversion:** Python 3.12, Torch 2.6.0+cpu, the pinned LeRobot exporter
  and SONIC export helpers. This profile does not contain Isaac.

Original Python patch versions are recorded for provenance; recreation requires
the same minor version and records the interpreter selected by uv. These are
Linux x86_64 profiles requiring glibc >=2.35. A compatible NVIDIA driver and
Vulkan/graphics support are additional simulator requirements. Package version
checks cannot establish those capabilities. Adroit's RHEL host needs an
appropriate container; the old Isaac 5.1 container is not implicitly upgraded.

Isaac Sim requires NVIDIA's license acceptance before its first import/startup.
After reviewing and accepting the applicable terms, headless users can supply
`OMNI_KIT_ACCEPT_EULA=YES` in the child process environment. The installer does
not accept terms automatically or persist this setting account-wide. Without
acceptance, even `from isaaclab.app import AppLauncher` can stop before any GPU
or environment is created. See
[NVIDIA's installation instructions](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_python.html).

The captures are not resolver-generated proofs of dependency closure. Existing
installations can contain upstream metadata inconsistencies or custom optional
dependency choices. Installation uses `--no-deps` deliberately to preserve the
captured versions rather than allowing an upstream installer to select a new
stack. Run `uv pip check --python PREFIX/bin/python` separately and inspect its
output. A successful `env check` means the captured versions match; it does not
replace that metadata check or runtime tests.

The GR00T profile includes a recorded correction to the capture:
`deepspeed==0.17.6`, required by the pinned GR00T package but absent from the
old environment. This installs the declared dependency without selecting a
different training backend. TorchCodec is pinned to the exact CPU wheel to
prevent the additional CUDA index from selecting a different local build.

The GPU runtime audit also found that importing DeepSpeed's compatibility
checks requires a CUDA compiler even when the selected Trainer uses ordinary
AdamW. PyTorch's CUDA runtime wheels alone do not provide that compiler. The
common setup therefore prepares user-local CUDA 12.8.1 compiler/runtime headers
from [NVIDIA's redistributions](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json),
with pinned component SHA-256 checks and retained licenses. It does not install
or change the host driver or a system CUDA installation. Component acquisition
and `nvcc --version` passed in the isolated release audit. Training qualification
is a separate gate. For direct interpreter use, export
`CUDA_HOME=PREFIX/toolchains/cuda-12.8.1` and prepend `$CUDA_HOME/bin` to `PATH`.

## Prepare dependency source checkouts

Use dedicated clean checkouts, rather than changing an active experiment's code:

```bash
git clone https://github.com/Kev-Park/GR00T-WholeBodyControl.git /path/to/sonic
git -C /path/to/sonic checkout --detach 81c7a50c803bc095f5cef5404472786c5b363aed
git clone https://github.com/Kev-Park/Isaac-GR00T.git /path/to/groot
git -C /path/to/groot checkout --detach 29c95b9cda2249b5285c84460c789d4fe3841d97
```

The SONIC revision is the actual installed `gear-client` export used by the
validated simulator/converter, not the sibling repository's newer HEAD. The
installer checks each supplied dependency's HEAD and tracked cleanliness and
never checks out another revision itself. Keep these source directories after
installation: their packages are editable.

## Plan, then create new environments

Run from the full DreamVLA checkout. `uv` must already be available. Installation
can consume substantial disk/network/CPU resources; review the host's account-wide
usage and storage first. These commands do not allocate GPUs, submit jobs or
change other users' processes.

```bash
python tools/environment.py plan simulation --prefix /new/envs/dreamvla-sim \
    --sonic-source /path/to/sonic
python tools/environment.py create simulation --prefix /new/envs/dreamvla-sim \
    --sonic-source /path/to/sonic

python tools/environment.py create groot --prefix /new/envs/dreamvla-groot \
    --groot-source /path/to/groot

python tools/environment.py create conversion --prefix /new/envs/dreamvla-conversion \
    --sonic-source /path/to/sonic
```

Each command creates a new environment, installs that profile's frozen packages,
installs only its required editable sources plus the common DreamVLA package,
and checks captured versions. An existing destination is rejected. A partial
failed installation is retained with `dreamvla_environment_receipt.json`; it is
not silently reused or deleted. The receipt contains the command plan, lock
hash and completion state. It is not a scientific-run receipt.
The current DreamVLA commit and dependency commits are included. Commit tracked
source edits before `create`; source identity and cleanliness are checked again
before editable installation in case a checkout changed during downloads.

The simulator profile installs the current project-owned Isaac Lab packages
from `Training/source`, not the latest Isaac Lab from PyPI. Moving all task and
compatibility code outside that fork is not part of this first packaging step.

## Configure code and asset locations

Set these in the shell that launches a workflow, replacing example paths:

```bash
export DREAMVLA_ROOT=/path/to/DreamVLA
export DREAMVLA_SONIC_REPO=/path/to/sonic
export GR00T_WHOLEBODYCONTROL_DIR="$DREAMVLA_SONIC_REPO"
export DREAMVLA_GROOT_REPO=/path/to/groot
export ISAAC_GROOT_DIR="$DREAMVLA_GROOT_REPO"
export DREAMVLA_ASSET_ROOT=/path/to/licensed/robot-and-scene-assets
```

Existing path overrides remain supported. The wheel does not contain the full
backend, meshes, model weights, references, statistics or datasets; retain the
source checkout and supply those separately. A checkpoint's companion metadata
and its original reference/evaluation recipe are required for performance work.

## Verify without starting Isaac

```bash
/new/envs/dreamvla-sim/bin/python -m dreamvla env check simulation
/new/envs/dreamvla-groot/bin/python -m dreamvla env check groot
/new/envs/dreamvla-conversion/bin/python -m dreamvla env check conversion
```

These commands use installed-package metadata only. They do not initialize
CUDA, import model weights or claim policy success. The original cluster-specific
scripts in `cluster/isaac62` remain historical/recovery entry points; they are
not called by the portable profile installer and can have different package sets.

## Fresh-environment qualification (2026-12-06)

The corrected installer at `96b8bff` completed on Linux x86_64 / glibc 2.35,
using new simulation, GR00T and conversion environments. A failed first attempt
was preserved: it exposed the TorchCodec build-selection and omitted DeepSpeed
requirements corrected above. The successful retry reused downloaded artifacts
and managed Python interpreters from that audit, not installed site-packages.

Independent checks passed for all three profiles:

| Profile | Compatible installed packages | CPU qualification checks |
| --- | ---: | ---: |
| Simulation | 269 | 6 passed |
| GR00T | 138 | 8 passed |
| Conversion | 146 | 8 passed |

Checks covered dependency metadata, strict profile versions, isolated Python
imports with user-site disabled, source origins, CPU tensors and core workflow
imports. GR00T policy, FlashAttention and TorchCodec imported; conversion
exporter/features, LeRobot and media libraries imported.

The new simulation runtime also passed a normal file-based, weight-free Kit
startup, three PhysX steps and clean exit (code 0) on RTX 6000 Ada / driver
595.91.07. Kit used a new portable cache/data directory. Its GPU contexts and
reservation were released. The validator at `b1f2536` clears its simulation
callbacks before closing Kit; the earlier debugger probe reached physics but
timed out during the test's incomplete cleanup.

Run the bounded validator from the checkout using the installed simulation
interpreter, after reviewing host CPU/GPU capacity and license prerequisites:

```bash
/path/to/workspace/envs/simulation/bin/python -I tools/validate_simulation.py \
    --headless --device cuda:0 --info --steps 3
```

Apply an external timeout when automating it. This script creates no robot,
model or task scene. Package installation and empty-stage physics qualification
do not establish full task success, rendering performance, training convergence,
or asset/model provisioning. Earlier inline startup probes crashed; the
qualified invocation is the normal file-based launcher above. The host OS,
GPU driver and system media libraries were existing prerequisites, not rebuilt.

The fresh GR00T runtime also loaded an existing private checkpoint read-only
and completed one synthetic observation request through `Gr00tPolicy.get_action`.
Motion-token output had shape `[1, 40, 64]`; each hand output had shape
`[1, 40, 7]`. All outputs were finite, and the process exited with code 0.
This test used existing external weights and a cached base processor, not
automatic model provisioning or a robot rollout. Normal network access was
required: an offline attempt failed because the pinned Transformers tokenizer
requests Hugging Face model metadata even with cached processor files.

Legacy OmniControl/retargeting environments are separate tools. They have not
been collapsed into these profiles or certified as recreated by this step.
