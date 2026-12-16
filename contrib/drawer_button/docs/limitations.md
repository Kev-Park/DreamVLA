# Controller and data contracts

## Policy interfaces

The PPO expert emits 64 residual channels and two hand primitives. The student
emits a full 64-channel SONIC token and 14 hand-joint targets. Keep these action
formats separate; the student token is sent to the decoder without adding or
multiplying the reference token again. See the [protocol](protocol.md).

The native GR00T launcher trains on the online dataset. Cached-feature/head-only
trainers use different sample windows and initialization rules. Configure those
workflows explicitly rather than mixing their statistics or export formats.
Frame-based epochs, action-window passes, and optimizer updates are different
quantities. Preserve preprocessing companions with exported weights.

## Expert history during DAgger

The PPO teacher observes its previous 66-dimensional residual action. A student
outputs 78-dimensional full-token/hand commands. A proxy such as

```text
residual_proxy = (student_full_token / reference_token - 1) / alpha
```

is not defined for zero reference channels and loses information after FSQ
rounding. `actions.previous_action_proxy` returns an unrepresentable mask.
Choose a compatible teacher-history convention for intervention collection.

`dagger.replay_plan` creates bounded takeover plans; `dagger.aggregate` checks
identity/label requirements when combining data. A campaign still needs explicit
collection, label alignment, training, and evaluation orchestration. Train only
on expert-labeled observations, or use a mask-aware trainer for suffix labels.
See [DAgger](../../../docs/DAGGER.md).

## Evaluation and services

Drawer acceptance uses 5 cm opening; `paper_success` uses 15 cm. Report the
selected key. The drawer second track varies reset/reference seeds; standing
button also varies the configured initial XY/yaw. Use the exact definitions in
the [protocol](protocol.md).

The model bridge connects trusted local processes on `127.0.0.1`; it is not an
authenticated remote inference endpoint. Only load trusted pickle/model inputs.
