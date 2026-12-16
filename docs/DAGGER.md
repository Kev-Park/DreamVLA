# DAgger workflows

DAgger adds expert supervision on states visited by a student policy. Keep the
reference bank, expert controller, token convention, and collection settings
consistent with the base dataset.

## A training round

1. Evaluate the current student on the development bank.
2. Run the student on training references and query the expert for labels.
3. Keep corrections according to the selected intervention and acceptance rules.
4. Aggregate retained corrections with the base data and earlier rounds.
5. Convert the cumulative dataset and recompute its normalization statistics.
6. Fine-tune a student with an explicit initialization and training budget.
7. Evaluate on the fixed held-out bank.

An attempt budget and a retained-episode count are different quantities. A
200-attempt round may produce fewer than 200 retained corrections. Keep the
final reporting bank separate from cases used to select interventions.

## Pick/walk collector

`collect_sonic_adapter.py` supports student-driven collection through
`--dagger-vla-checkpoint` and `--gr00t-service`. Start the model service as shown
in the [pick/walk guide](PICK_WALK.md), then inspect the collector's DAgger options:

```bash
cd "$DREAMVLA_ROOT/Training"
"$SIM_PY" "$RSL/collect_sonic_adapter.py" --help
```

The collector exposes different intervention protocols:

| Option | Role |
| --- | --- |
| `--dagger-beta` | Probability the expert drives a replanning chunk |
| `--dagger-trigger` | Stochastic or disagreement-based intervention selection |
| `--dagger-rescue` | A separate student attempt followed by an expert-takeover retry |
| `--dagger-rescue-window-s` | Restrict the rescue takeover window before grasp |
| `--dagger-rollouts` | Attempts per selected demonstration/reference |
| `--dagger-motion-ids` | Explicit subset for student rollouts |
| `--dagger-demo-root` | Base demonstrations used by the collection recipe |

Choose one protocol deliberately and preserve its settings across comparisons.
A failure-conditioned retry is selective intervention, while per-chunk mixing
switches the driving policy during a rollout. Do not combine their statistics
without identifying the protocol.

For every training observation, the target must be the expert action for that
state, even when the student supplied the executed action. Preserve expert token
and hand-command labels; do not substitute student actions or re-encoded nominal
reference tokens. If only an intervention suffix is labeled, the trainer must
honor its supervision mask.

## Drawer/button utilities

The drawer/button package provides `dagger.replay_plan` and `dagger.aggregate`
for replay planning and dataset aggregation. The PPO expert's previous action
contains residual channels; the GR00T student outputs full tokens and hand targets.
A full token cannot generally be inverted into the exact previous residual after
FSQ quantization, particularly when a reference channel is zero. Supply a
compatible teacher-history convention before using these utilities for a campaign.
See the [controller and data contracts](../contrib/drawer_button/docs/limitations.md).

## Training and aggregation

Use one cumulative dataset per round. Recompute statistics over the complete
aggregate; do not copy cached normalization from a shard or earlier round.
Deduplicate by episode identity/content, not only by destination filename.

Specify whether each round starts from the public pretrained GR00T model or
continues the prior student. These are different optimization schedules. Record
effective batch size, optimizer, learning rate/schedule, frame exposure, saved
checkpoint, and evaluation-bank identity with the results.
