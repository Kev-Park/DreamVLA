# Evaluation and rendering

Evaluate experts and students on the same fixed held-out reference bank when
comparing performance. Keep scene/reset settings, SONIC identity, robot joint
order, reference initialization, horizon, and decoder behavior consistent.

## Commands

- Pick/walk: [serve, evaluate, and render](PICK_WALK.md#serve-evaluate-and-render).
- Drawer/button: [student evaluation](../contrib/drawer_button/README.md#evaluate-the-student).

Use sequential single-environment student evaluation where required by the
recorder. Parallelize with disjoint case subsets and independent output paths.
Do not replace failed held-out attempts with successful retries.

## Metrics

| Task | Meaning |
| --- | --- |
| Pick/walk student | Physical object hold: lift above rest height, proximity to the simulated palm, and a consecutive-hold duration; the evaluator reports its thresholds and diagnostic counters |
| Drawer | `accepted`: final-second opening >5 cm and episode/upright checks; `paper_success`: final-second opening >15 cm |
| Standing button | Reference-time-gated fingertip touch, episode completion, upright/foot constraints; panel animation is visual |

Report the actual metric key and successes/attempts. Drawer acceptance and
paper-success thresholds are different metrics. Standing-button success is a
touch objective rather than a simulated force/depression measurement. See the
[drawer/button protocol](../contrib/drawer_button/docs/protocol.md) for exact rules.

For tracking error, specify the joint set, reference-time alignment, averaging
across frames/episodes, and coordinate convention. World-coordinate MPJPE and
root-aligned MPJPE answer different questions. State the unit explicitly;
1 cm equals 10 mm.

## Evaluation tracks

Drawer/button `repeatability` uses seeded resets. `fresh_start` changes seeds;
standing button also applies its configured XY/yaw perturbations. For drawer,
the second track changes seeds rather than adding a new pose-randomization range.

Keep held-out references separate from training and DAgger-development data.
Record case-level outcomes, reference IDs/hashes, reset seeds, checkpoint identity,
and timing settings alongside aggregate scores.

## Videos

Pick/walk `play_vla_sonic.py` writes third-person and ego-camera MP4 files.
Drawer/button recording writes `ego_view.mp4` and per-episode numeric data.
Use the same checkpoint, decoder, initialization, and horizon as evaluation.

Inspect a recording's duration, frame count, framing, robot/object visibility,
and synchronization. Use numeric task metrics for reported success rates.
Record motion/reference IDs with clips so qualitative examples remain attributable.

To summarize pick/walk trajectory dumps:

```bash
"$CONVERT_PY" cluster/mpjpe_report.py '/path/to/run/eval*_traj.npz' \
  --output /path/to/run/mpjpe.json
```

Run from the repository root. This helper reports both world-coordinate and
root-translation-aligned errors for the saved body-landmark mapping.
