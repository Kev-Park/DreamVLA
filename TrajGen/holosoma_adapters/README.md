# Holosoma reference adapters

These adapters turn OmniControl joint trajectories into 29-body-DoF G1 pick
references using object-interaction retargeting. They also provide static-pick
refinement and walking/pick stitching utilities.

## Dependencies

Use the [DreamVLA Holosoma fork](https://github.com/Kev-Park/holosoma), based on
[Holosoma](https://github.com/amazon-far/holosoma), and follow its retargeting
installation instructions. Retargeting uses its own environment; it is separate
from the simulation, GR00T, and conversion profiles. The output adapter runs
with DreamVLA's simulation/reference utilities.

Supply an OmniControl `results.npy` batch containing 22-joint human trajectories.
Use independent output directories for each generated batch.

## Export a human motion

In the Holosoma retargeting environment, run from the DreamVLA root:

```bash
python TrajGen/holosoma_adapters/export_to_holosoma.py \
  0 /path/to/results.npy /path/to/holosoma_input
```

The positional index selects one motion. The output `pick_0.npz` contains joint
positions, height, and an object trajectory for `object_interaction` retargeting.

## Retarget to G1

From the Holosoma retargeting package directory containing `examples/`:

```bash
python examples/robot_retarget.py \
  --task-type object_interaction --robot g1 --data-format smplx \
  --task-name pick_0 --data-path /path/to/holosoma_input \
  --save-dir /path/to/holosoma_output --task-config.object-name mustard
```

Use the object geometry and contact settings matching the intended reference.
Keep foot-sticking, solver, and task configuration with the output.

## Convert to a DreamVLA reference

From DreamVLA's `TrajGen` directory, using the simulation/reference interpreter:

```bash
mkdir -p /path/to/references/pick/train
HS_PKL_DOF=29 HS_REFINE_MODE=al HS_REFINE_ARM=1 "$SIM_PY" \
  holosoma_adapters/holosoma_to_pkl.py \
  /path/to/holosoma_output/pick_0_original.npz \
  /path/to/references/pick/train/pick_0
```

The adapter writes `pick_0.pkl` with root poses, body joints, grasp timing/location,
and object poses. `HS_PKL_DOF=29` retains waist roll/pitch. Keep the configured
lead-in, grasp hold, refinement, and object calibration consistent with the
policy's initialization settings.

## Walk-and-pick

`stitch_static_approach.py` combines walking and static-pick pools, matching
motion IDs and aligning hand/object trajectories in the bottle/heading frame:

```bash
cd "$DREAMVLA_ROOT/TrajGen"
"$SIM_PY" holosoma_adapters/stitch_static_approach.py \
  /path/to/walking_pool /path/to/static_pick_pool /path/to/output_walk_pick
```

Supply compatible 29-DoF input banks. The stitch retains the walking lower body
through its final footfall, blends into the pick segment, and updates grasp
timing. Check the resulting approach, contacts, object calibration, and full
interaction before using a bank for expert training. Keep train/eval inputs
separate and retain the input/output manifest.

For batch processing, inspect `gen_dataset.sh` and its environment/path settings
before use. The individual commands above avoid its site-specific environment
activation and shared-output defaults.
