# Pick and walk-and-pick

These tasks share the pick-HOI environment and SONIC token adapters. Use a
static-pick reference bank for pick, or a walking-prefix bank for walk-and-pick.
Keep separate training and held-out banks.

Complete [installation](ENVIRONMENTS.md), [asset setup](EXTERNAL_ASSETS.md), and
[reference preparation](REFERENCES.md). The examples use the public SONIC ONNX
pair, a 29-body-DoF robot, additive residuals, and a user-generated reference bank.

## Configure a run

Export the environment paths from the installation guide, then set:

```bash
export RUN=/path/to/runs/pick
export TRAIN_REFS=/path/to/references/pick/train
export EVAL_REFS=/path/to/references/pick/eval
export RSL="$DREAMVLA_ROOT/Training/scripts/reinforcement_learning/rsl_rl"
export SONIC_ENCODER="$DREAMVLA_SONIC_REPO/gear_sonic_deploy/policy/release/model_encoder.onnx"
export SONIC_DECODER="$DREAMVLA_SONIC_REPO/gear_sonic_deploy/policy/release/model_decoder.onnx"
mkdir -p "$RUN"
cd "$DREAMVLA_ROOT/Training"
```

Choose the control/physics configuration before training. Carry its task ID,
robot articulation, residual transform/scale, reference timing, object settings,
and SONIC files into collection and evaluation. Pass explicit reference paths
rather than relying on example-data defaults.

## Train the residual expert

In the simulation environment:

```bash
"$SIM_PY" "$RSL/train_sonic_adapter.py" --headless \
  --task Isaac-Motion-Tracking-Pick-HOI-v0 \
  --ref-motions-path "$TRAIN_REFS" --waist-dof 29 \
  --sonic-encoder-onnx "$SONIC_ENCODER" --sonic-decoder-onnx "$SONIC_DECODER" \
  --residual-transform additive_free --residual-scale 0.1 \
  --num_envs 1024 --max_iterations 5000 --seed 0
```

Choose the environment count for available GPU memory. Training writes the run
configuration and checkpoints under `Training/logs/rsl_rl/g1_sonic_adapter/`.
Set `EXPERT` to the chosen checkpoint's absolute path; do not rely on automatic
latest-checkpoint discovery when collecting an experiment dataset.

```bash
export EXPERT=/path/to/your/training/run/model_4999.pt
```

For expert playback, use `play_sonic_adapter.py --path "$EXPERT"` and supply the
same task, reference, articulation, and residual arguments. See its `--help`
for video and motion-selection options.

## Collect demonstrations

```bash
"$SIM_PY" "$RSL/collect_sonic_adapter.py" --headless \
  --task Isaac-Motion-Tracking-Pick-Cam-HOI-v0 --num_envs 1 \
  --checkpoint-path "$EXPERT" --ref-motions-path "$TRAIN_REFS" --waist-dof 29 \
  --sonic-encoder-onnx "$SONIC_ENCODER" --sonic-decoder-onnx "$SONIC_DECODER" \
  --residual-transform additive_free --residual-scale 0.1 \
  --num-samples 200 --rollout-length 500 --seed 0 \
  --output-directory "$RUN/raw/base"
```

`--num-samples` is a target number of successful demonstrations, not an attempt
budget. The deterministic collector sweeps each motion once; the actual number
saved depends on successful attempts. Review its output count before training.
For retries, use new output directories and an explicit motion subset/seed;
`--sample-expert-actions` samples the expert policy rather than its mean.

`--rollout-length` is a control-step cap at 50 Hz. Choose it to cover the reference
and task interaction. Walking references may need a longer horizon; configure
the same cap in evaluation. `--skip-start-frames` and `--start-pregrab-margin`
change initialization and must remain consistent across stages.

## Convert to LeRobot

Use the conversion interpreter and the pinned SONIC exporter:

```bash
"$CONVERT_PY" "$DREAMVLA_SONIC_REPO/gear_sonic/scripts/convert_isaac_hdf5_to_lerobot.py" \
  --hdf5-root "$RUN/raw/base" --recursive \
  --output-path "$RUN/lerobot/base" --fps 50 \
  --task-prompt "pick up the mustard bottle"
```

Confirm the converter uses recorded `obs/motion_token` targets. These are the
expert's full decoder tokens; re-encoding the uncorrected reference produces a
different target. Preserve hand commands, frame ordering, and video alignment.
Do not train on zero-filled token columns. Keep `meta/info.json`, Parquet, videos,
and metadata together. See [conversion guidance](../cluster/FASTER_CONVERSION.md)
for larger datasets.

## Fine-tune GR00T

Set the public base-model path from [model setup](EXTERNAL_ASSETS.md). Compute a
nominal 5.7-frame-pass budget at effective batch 16:

```bash
export BASE_MODEL=/path/to/public-models/base
export DATASET="$RUN/lerobot/base"
export FT_STEPS=$("$CONVERT_PY" -c 'import json,math,os; from pathlib import Path; n=json.loads((Path(os.environ["DATASET"])/"meta/info.json").read_text())["total_frames"]; print(math.ceil(5.7*n/16))')

cd "$DREAMVLA_GROOT_REPO"
"$GROOT_PY" gr00t/experiment/launch_finetune.py \
  --base-model-path "$BASE_MODEL" --dataset-path "$DATASET" \
  --embodiment-tag unitree_g1_sonic --num-gpus 1 --global-batch-size 16 \
  --learning-rate 1e-4 --warmup-ratio 0.0 \
  --max-steps "$FT_STEPS" --output-dir "$RUN/checkpoints" \
  --experiment-name base
```

The launcher uses AdamW. Keep the effective batch, learning-rate schedule, and
frame budget explicit when comparing runs. Its distributed sampler and action
chunking define sample visitation. Preserve the saved processor, normalization,
embodiment configuration, and model weights together.

## Serve, evaluate, and render

The GR00T server runs in the model environment; Isaac runs in the simulation
environment on the same host. In one terminal:

```bash
export STUDENT=/path/to/saved/gr00t/checkpoint
"$GROOT_PY" "$RSL/serve_gr00t_policy.py" \
  --checkpoint "$STUDENT" --device cuda:0 --ready-file "$RUN/gr00t_service.json"
```

Use a new descriptor path for each server. In another terminal with the same
paths exported:

```bash
cd "$DREAMVLA_ROOT/Training"
"$SIM_PY" "$RSL/eval_vla_sonic.py" --headless \
  --vla-checkpoint "$STUDENT" --gr00t-service "$RUN/gr00t_service.json" \
  --ref-motions-path "$EVAL_REFS" --waist-dof 29 \
  --decoder-onnx "$SONIC_DECODER" --num-envs 1 --num-episodes 100 \
  --max-steps-per-episode 500 --chunk-size 8 \
  --traj-dump "$RUN/eval" > "$RUN/evaluation.log" 2>&1
```

For third-person and ego-camera videos:

```bash
"$SIM_PY" "$RSL/play_vla_sonic.py" --headless \
  --vla-checkpoint "$STUDENT" --gr00t-service "$RUN/gr00t_service.json" \
  --ref-motions-path "$EVAL_REFS" --waist-dof 29 \
  --decoder-onnx "$SONIC_DECODER" --num-episodes 3 \
  --max-steps-per-episode 500 --chunk-size 8 --record-video "$RUN/video"
```

Keep initialization, horizon, chunk size, and decoder the same for evaluation
and rendering. Stop the server when finished. See [evaluation](EVALUATION.md)
for metric definitions and [DAgger](DAGGER.md) for additional training rounds.
