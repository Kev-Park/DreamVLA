# Motion references

Reference motions define the robot's approach, reach, and interaction timing.
Generate or retarget them before training a residual expert. Motion PKL pools
are not distributed with DreamVLA.

## Reference preparation stages

1. Generate a human joint trajectory with [OmniControl](../TrajGen/README.md),
   or supply an authorized motion source with the required joint schema.
2. Retarget it to the G1 articulation using the task's retargeter.
3. Refine interaction targets, contacts, and timing for the task.
4. Assemble separate training and held-out reference banks.

The `TrajGen/sample` directory contains task-specific generator/retargeter code,
not a downloadable training dataset. Its scripts can expect task-specific input
filenames. Supply those inputs before running them.

## Pick and walking references

For 29-body-DoF references, use the [Holosoma adapters](../TrajGen/holosoma_adapters/README.md).
The task-local PyRoki pick retargeter uses a 27-body-DoF articulation; pair its
outputs with the corresponding 27-DoF environment rather than the 29-DoF examples
in the pick/walk guide. Human-motion generation is described in
[trajectory generation](../TrajGen/README.md). A walking-prefix reference
must use the same articulation, joint order, coordinate conventions, and object
calibration as its pick segment. Retain grasp timing after any prefix or timing
change. Do not concatenate incompatible motions solely by filename.

Point the RL/collection/evaluation scripts at the resulting bank using
`--ref-motions-path`. Use absolute paths. Keep the training articulation consistent
with the bank: 27- and 29-body-DoF references are not interchangeable.

## Drawer and button references

These workflows generate target-specific references from retargeted base motions.
Supply your own standing/squatting drawer base motions or standing button base.
They are motion inputs, not pretrained policy weights.

```bash
export BASE_STAND=/path/to/base_motions/drawer_stand.pkl
export BASE_SQUAT=/path/to/base_motions/drawer_squat.pkl
export RUN=/path/to/runs/drawer

"$SIM_PY" -m dreamvla_drawer_button prepare-references --task drawer --count 200 \
  --base-stand "$BASE_STAND" --base-squat "$BASE_SQUAT" \
  --output "$RUN/generated" --plan "$RUN/reference_plan.json"

JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' "$SIM_PY" -m dreamvla_drawer_button \
  refs-drawer-stand --point-plan "$RUN/reference_plan.json"
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' "$SIM_PY" -m dreamvla_drawer_button \
  refs-drawer-squat --point-plan "$RUN/reference_plan.json"
```

For button, use `--task standing_button --base-button /path/to/base_button.pkl`
when preparing the plan, then `refs-button --plan PLAN`.

## Splits and reference counts

Generate held-out target/reference banks separately. `prepare-references --seed`
controls the target plan. Do not reuse a training motion under a different name
as a held-out example: compare contents as well as filenames.

Record original reference counts separately from augmented counts and successful
recorded episodes. A bank of 200 references is not necessarily 200 successful
demonstrations. If using nested budgets, keep the 10-reference subset inside the
50-reference subset, and the 50 inside the 200.

Retain an ordered manifest with motion hashes, frame rate, articulation/joint
order, phase/grasp metadata, augmentation settings, and train/eval membership.
Only load pickle files from trusted sources.
