# Motion generation and retargeting

TrajGen generates human joint trajectories, retargets them to the G1, and refines
task interaction references. See the root [reference guide](../docs/REFERENCES.md)
for bank organization and train/evaluation splits.

Generated motion PKL pools are not included. Keep outputs in your own data
workspace, and supply the required input motions before running task scripts.

## Human-motion environment

OmniControl uses a separate environment from Isaac and GR00T. From `TrajGen`:

```bash
conda env create -f environment.yml
conda activate omnicontrol
python -m spacy download en_core_web_sm
pip install git+https://github.com/openai/CLIP.git
```

Acquire the [OmniControl model](https://drive.google.com/file/d/1oTkBtArc3xjqkYD6Id7LksrTOn3e1Zud/view)
and place its checkpoint at `save/omnicontrol_ckpt/model_humanml3d.pt`, with
its model configuration/normalization companions. Follow
[OmniControl's setup](https://github.com/neu-3dvi/OmniControl) for the matching
HumanML inputs and their access conditions.

## Generate a pick motion batch

Run from `TrajGen` in the OmniControl environment:

```bash
python -m sample.generate \
  --model_path ./save/omnicontrol_ckpt/model_humanml3d.pt \
  --num_repetitions 1 --task pick --output_dir sample/Pick_sim --batch_size 128
```

The following task-local pipeline targets the 27-body-DoF G1. For 29-body-DoF
reference generation, use the [Holosoma adapters](holosoma_adapters/README.md).
Run the task-local retargeter and refinement script in
the reference-utility environment. From `TrajGen`, with `SIM_PY` configured:

```bash
cd sample/Pick_sim
"$SIM_PY" retarget.py
cd ../Pick_sim1
"$SIM_PY" refine_motions_al.py
```

These scripts use task-specific relative input/output paths. Read their input
settings before running a different task, and preserve existing output data.
The `collect_*.sh` scripts combine the stages but also activate named environments
and clear output directories; use the individual stage commands for a new setup.

## Other task generators

Task code is organized under `sample/<task>_sim` and its retargeting/refinement
siblings. Drawer generators use retargeted standing/squatting base motions;
button generators use a standing-button base. Provide your own base motion
paths to the [drawer/button reference workflow](../docs/REFERENCES.md#drawer-and-button-references).
Other included generators cover reaching, kicking, punching, jumping, sitting,
and bimanual interactions.

To inspect generated trajectories, run from `TrajGen/sample`:

```bash
"$SIM_PY" visualize_trajectories.py --folder Pick_sim2 --id YOUR_MOTION_ID
```

## Optional SMPL fitting

The [joints-to-SMPL tool](visualize/joints2smpl/README.md) fits a body model to
3D joint trajectories. It uses the included mean-initialization HDF5 file and
separately acquired SMPL body models/priors. Robot reference retargeting and
SMPL mesh visualization are separate stages.

## Attribution

Motion synthesis builds on [OmniControl](https://github.com/neu-3dvi/OmniControl).
Retain its [MIT notice](../LICENSES/OmniControl-MIT.txt) and the notices for CLIP,
PyTorch3D, SMPL/SMPL-X, and any input datasets. Code licenses do not replace
model or dataset access terms.
