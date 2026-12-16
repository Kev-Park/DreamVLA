# Installation

## Host requirements

- Linux x86_64 with glibc 2.35 or newer.
- An NVIDIA GPU, compatible driver, and Vulkan/graphics support for Isaac Sim 6.2.
- Git, Git LFS, `uv`, a bootstrap Python 3.10+ interpreter, and network access.
- FFmpeg and FFprobe on `PATH` for video conversion and inspection.
- Disk space for the three runtimes, dependency checkouts, model downloads, and
  generated data. Isaac's packages and caches alone require tens of gigabytes.

Isaac Sim's terms must be accepted before startup. After reviewing the applicable
terms, headless processes can use `OMNI_KIT_ACCEPT_EULA=YES`. See
[NVIDIA's installation guide](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_python.html).

## Create the workspace

Run from the full DreamVLA checkout:

```bash
python tools/setup.py plan --prefix /path/to/dreamvla-workspace
python tools/setup.py create --prefix /path/to/dreamvla-workspace
```

`plan` prints the installation actions. `create` downloads pinned dependency
sources, creates three environments, installs the project, and prepares a
user-local CUDA 12.8.1 compiler toolchain. It does not change the host driver.
Use a new destination: existing environments and dependency checkouts are not
replaced. The setup writes its state to `dreamvla_workspace.json` under the prefix.

```text
dreamvla-workspace/
  envs/
    simulation/
    groot/
    conversion/
  sources/
    sonic/
    groot/
  toolchains/cuda-12.8.1/
  dreamvla_workspace.json
```

| Environment | Python | Key dependencies | Workflows |
| --- | --- | --- | --- |
| `simulation` | 3.12 | Isaac Sim 6.2, Torch 2.11.0+cu128, RSL-RL 3.0.1 | RL, collection, evaluation, rendering, reference utilities |
| `groot` | 3.10 | Torch 2.7.1+cu128, Isaac-GR00T, FlashAttention | GR00T fine-tuning and serving |
| `conversion` | 3.12 | Torch 2.6.0+cpu, LeRobot, media/export libraries | Raw recording conversion |

Do not install the GR00T dependency stack into the simulator interpreter.
Keep the source checkouts: packages are installed editable from those locations.
The installation pins are in `src/dreamvla/environments/profiles.json` and its
adjacent lock files. Original human-motion synthesis and retargeting have
additional prerequisites described in [reference generation](REFERENCES.md).

## Configure paths

From the DreamVLA repository root:

```bash
export DREAMVLA_ROOT="$PWD"
export DREAMVLA_WORKSPACE=/path/to/dreamvla-workspace
export DREAMVLA_SONIC_REPO="$DREAMVLA_WORKSPACE/sources/sonic"
export DREAMVLA_GROOT_REPO="$DREAMVLA_WORKSPACE/sources/groot"
export GR00T_WHOLEBODYCONTROL_DIR="$DREAMVLA_SONIC_REPO"
export ISAAC_GROOT_DIR="$DREAMVLA_GROOT_REPO"
export DREAMVLA_ASSET_ROOT=/path/to/dreamvla-assets
export CUDA_HOME="$DREAMVLA_WORKSPACE/toolchains/cuda-12.8.1"
export PATH="$CUDA_HOME/bin:$PATH"

export SIM_PY="$DREAMVLA_WORKSPACE/envs/simulation/bin/python"
export GROOT_PY="$DREAMVLA_WORKSPACE/envs/groot/bin/python"
export CONVERT_PY="$DREAMVLA_WORKSPACE/envs/conversion/bin/python"
```

These names are shell conveniences used throughout the guides. Asset preparation
creates outputs beneath `DREAMVLA_ASSET_ROOT`; use a new directory for new builds.
Continue with [assets and models](EXTERNAL_ASSETS.md).

## Run commands in a managed environment

Call the interpreter directly, or use the workspace dispatcher:

```bash
"$SIM_PY" -m dreamvla task list
"$SIM_PY" -m dreamvla setup run \
  --prefix "$DREAMVLA_WORKSPACE" groot -- -m dreamvla --help
```

The dispatcher selects the interpreter and exports dependency paths and the
GR00T CUDA compiler location. `--asset-root PATH` can be supplied during setup
to record an asset root for dispatched commands.

## Check the installation

```bash
"$SIM_PY" -m dreamvla env check simulation
"$GROOT_PY" -m dreamvla env check groot
"$CONVERT_PY" -m dreamvla env check conversion

# Start and close an empty simulator stage.
"$SIM_PY" -I tools/validate_simulation.py --headless --device cuda:0 --steps 3
```

Environment checks compare installed package metadata with the pins. Simulator
startup additionally requires a working graphics driver and accepted license.
See [troubleshooting](TROUBLESHOOTING.md) for failures.

## Individual environment management

For custom workspace layouts, use `tools/environment.py`:

```bash
python tools/environment.py list
python tools/environment.py plan simulation --prefix /new/envs/simulation \
  --sonic-source /path/to/pinned/sonic
python tools/environment.py create simulation --prefix /new/envs/simulation \
  --sonic-source /path/to/pinned/sonic
```

GR00T uses `--groot-source`; conversion uses `--sonic-source`. Each dependency
checkout must match the revision recorded in the profile. Failed installations
retain a partial receipt; use a new destination after resolving the failure.
