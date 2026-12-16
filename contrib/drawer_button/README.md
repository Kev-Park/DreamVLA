# Drawer and standing button

This guide covers reference generation, SONIC residual PPO, demonstration
collection, LeRobot conversion, GR00T fine-tuning, and closed-loop evaluation.

## Setup

Complete the root [installation](../../docs/ENVIRONMENTS.md) and
[asset preparation](../../docs/EXTERNAL_ASSETS.md). Use the root `dreamvla`
installation, which provides `dreamvla_drawer_button` and `dreamvla-tasks`.
The commands below use the corresponding managed environment interpreter.

Supply retargeted drawer standing/squatting base motions or a standing-button
base motion as described in [reference preparation](../../docs/REFERENCES.md).
No motion pools or trained policies are bundled.

See [data and evaluation protocol](docs/protocol.md) for timing, token/hand
interfaces, and metrics, and [controller contracts](docs/limitations.md) for
training and DAgger compatibility requirements.

## Workflow

Export the paths from the installation guide in each terminal. Use absolute
paths for your base motions, run directory, and public GR00T base model.

```bash
export DREAMVLA_ROOT="$PWD"
export DREAMVLA_RUN=/path/to/runs/drawer
export BASE_STAND=/path/to/base_motions/drawer_stand.pkl
export BASE_SQUAT=/path/to/base_motions/drawer_squat.pkl
```

### Prepare references

`prepare-references` creates a seeded, nested target plan and hashes the
generators/base motions. The drawer mixes standing
and squatting references; the button task is standing-only.

```bash
"$SIM_PY" -m dreamvla_drawer_button prepare-references --task drawer --count 200 \
  --base-stand "$BASE_STAND" \
  --base-squat "$BASE_SQUAT" \
  --output "$DREAMVLA_RUN/generated" --plan "$DREAMVLA_RUN/reference_plan.json"
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu "$SIM_PY" -m dreamvla_drawer_button \
  refs-drawer-stand --point-plan "$DREAMVLA_RUN/reference_plan.json"
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu "$SIM_PY" -m dreamvla_drawer_button \
  refs-drawer-squat --point-plan "$DREAMVLA_RUN/reference_plan.json"
```

The outputs are in `generated/stand` and `generated/squat`. Place the selected
reference files in one training directory and generate a separate held-out
library with a different target seed. Reference pickles are trusted inputs;
do not load untrusted files. Button planning uses `--task standing_button`
and `--base-button PATH`; run `refs-button --plan PLAN` afterward. Use a new output directory for button reference generation.

### Train the expert

In the simulation environment, prepare assets and check dependencies. Run simulation
commands from `Training`, as required by DreamControl's common motion code.
Choose an allocated GPU explicitly; physical GPU indices are never hardcoded.

```bash
cd "$DREAMVLA_ROOT/Training"
"$SIM_PY" -m dreamvla_drawer_button doctor --stage isaac
CUDA_VISIBLE_DEVICES=0 "$SIM_PY" -m dreamvla_drawer_button train-ppo \
  --task drawer --references /path/to/train_references --output "$DREAMVLA_RUN/ppo" \
  --iterations 9000 --num-envs 2048 --device cuda:0
```

Choose `--iterations` and `--num-envs` for the training budget. Use
`--resume` with matching configuration to continue a saved run.

### Evaluate and collect

Create one fixed evaluation bank, evaluate the expert, then collect.
Replace the checkpoint filename with the actual saved file. The preparation
step rejects train/eval reference-content overlap.

```bash
"$SIM_PY" -m dreamvla_drawer_button prepare-run --task drawer \
  --train-references /path/to/train_references --eval-references /path/to/heldout_references \
  --teacher-checkpoint "$DREAMVLA_RUN/ppo/model_8999.pt" --output "$DREAMVLA_RUN/config"
CUDA_VISIBLE_DEVICES=0 "$SIM_PY" -m dreamvla_drawer_button record \
  --config-dir "$DREAMVLA_RUN/config" --mode teacher_eval --episodes 100 \
  --track repeatability --output "$DREAMVLA_RUN/expert_eval" --device cuda:0
CUDA_VISIBLE_DEVICES=0 "$SIM_PY" -m dreamvla_drawer_button record \
  --config-dir "$DREAMVLA_RUN/config" --mode collect --episodes 200 --max-attempts 2000 \
  --output "$DREAMVLA_RUN/raw" --device cuda:0
```

Collection retries toward a success quota within the explicit attempt cap.
Evaluation always runs exactly the requested bank prefix, including failures.
Evaluate the expert before collecting training demonstrations.

### Convert the data

In the conversion environment, convert only accepted, matching-scene
episodes. Video/array/provenance checks run before opening the output dataset.

```bash
"$CONVERT_PY" -m dreamvla_drawer_button convert "$DREAMVLA_RUN/raw" "$DREAMVLA_RUN/lerobot"
```

### Fine-tune GR00T

In the GR00T environment, inspect the frame-based budget before training.
This recipe freezes the VLM, fits state/action normalization from the selected
data, trains the action components, and predicts absolute full SONIC tokens.

```bash
"$GROOT_PY" -m dreamvla_drawer_button finetune --dataset "$DREAMVLA_RUN/lerobot" \
  --base-model /path/to/GR00T-N1.7-3B --output "$DREAMVLA_RUN/student" --dry-run
"$GROOT_PY" -m dreamvla_drawer_button finetune --dataset "$DREAMVLA_RUN/lerobot" \
  --base-model /path/to/GR00T-N1.7-3B --output "$DREAMVLA_RUN/student" \
  --epochs 5.7 --batch-size 16 --learning-rate 1e-4 --scheduler constant
```

Multi-GPU uses the GR00T environment
with `python -m torch.distributed.run --standalone --nproc-per-node N -m
dreamvla_drawer_button.finetune ...`; batch size remains the effective batch
across ranks and gradient accumulation. Keep the learning-rate schedule and initialization explicit.

## Standing-button variant

Use `standing_button` instead of `drawer` in `prepare-references`, `train-ppo`,
and `prepare-run`, and use separate run/train/eval directories. Prepare button
references from your own base motion:

```bash
"$SIM_PY" -m dreamvla_drawer_button prepare-references \
  --task standing_button --count 200 --base-button /path/to/base_button.pkl \
  --output /path/to/button/generated --plan /path/to/button/reference_plan.json
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' "$SIM_PY" \
  -m dreamvla_drawer_button refs-button --plan /path/to/button/reference_plan.json
```

Then follow the same expert training, recording, conversion, and fine-tuning
stages with the button reference banks and run configuration.

## Evaluate the student

Serve the student in the GR00T environment, then evaluate in the Isaac
environment. Use separate outputs and ports/server processes for concurrent
evaluation tracks. Both processes must run on the same host (loopback bridge).

```bash
CUDA_VISIBLE_DEVICES=0 "$GROOT_PY" -m dreamvla_drawer_button serve \
  --model-path "$DREAMVLA_RUN/student" --port 5777 --device cuda:0
# Separate terminal, Isaac environment, cwd Training:
CUDA_VISIBLE_DEVICES=1 "$SIM_PY" -m dreamvla_drawer_button record \
  --config-dir "$DREAMVLA_RUN/config" --mode eval --episodes 100 --server-port 5777 \
  --track repeatability --output "$DREAMVLA_RUN/student_repeatability" --device cuda:0
```

Repeat with `--track fresh_start`. Read the track definitions in
[the protocol](docs/protocol.md); do not describe seed-only variation as a
new randomized-scene test. Model artifact hashes and bank hashes are recorded
so resumed evaluation cannot silently combine different students.

## Development

```bash
python -m pip install -e '.[dev]'
CUDA_VISIBLE_DEVICES='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest contrib/drawer_button/tests
```

Run these commands from the repository root. Install Torch in the development
environment to include the optional Torch-dependent contracts.

`dreamvla_drawer_button/isaac/` holds isolated task/controller implementations;
`contracts.py` defines the data interface; `run_config.py` manages
reference/evaluation manifests; `rollout.py`, `convert.py`, `finetune.py` and
`serve.py` are the stage entrypoints. `dagger.py` and the history proxy are
planning/aggregation utilities; see the [DAgger guide](../../docs/DAGGER.md).

Licensing and upstream attribution are in [NOTICE.md](NOTICE.md) and `LICENSE`.
