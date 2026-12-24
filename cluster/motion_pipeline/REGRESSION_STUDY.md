# Unified reconstruction regression study

This study compares the approved December 23 motion bundle, the original
unified run and a revised selection rule. All six clips retain their source
video, calibrated object, scene, camera registration and Holosoma initialization.
The approved trajectories are used only for comparison.

## Diagnosis

The original unified run passed digit proximity on 543/543 moving frames
and static support on 503/543. The approved references passed 539 and 510
respectively. Both sets had zero detected robot penetrations in the 240 Hz
scan. This discrepancy points to grasp and selection quality.

| Clip | Approved static frames | Unified static frames | Unified p95 drift, mm | Relevant stage evidence |
|---|---:|---:|---:|---|
| 01 | 55 | 54 | 10.01 | Normal pass reduced support from 55 to 54 and raised drift from 4.52 mm |
| 02 | 47 | 46 | 17.60 | Normal pass improved support from 41 to 46 but increased drift |
| 03 | 88 | 88 | 93.69 | Normal pass raised support from 0 to 88 with additional drift |
| 04 | 106 | 97 | 93.84 | Close hands disabled the retry despite residual reach error |
| 05 | 93 | 107 | 17.17 | Existing centered search worked without a placement retry |
| 06 | 121 | 111 | 20.57 | Late support failures and torso residual did not activate the retry |

The original retry predicate required a hand-proximity miss at 10 mm. That
test passed every moving frame after the grasp solve for every clip. None
received a retry. The historical approved trials used additional reach
attempts with a supported placement correction on clips 01, 04 and 06.
Clip04's first unified grasp also missed the 2 mm digit pair test on three
frames. Clip06 retained a large final pose residual. These diagnostics were
available before selection.

A second issue was unconditional promotion of normal refinement after
collision and limit checks. Its objective improves approximate normal and
force alignment. The independently computed static test can worsen, as
clip01 demonstrates. Normal-error reduction alone cannot select the best
grasp.

## Shared selection rule

Use the existing measured outcomes to select whole trajectories. Keep
sampled clearance and joint limits first. Rank frames passing both the
digit and static tests, digit count, static count, proximity, smaller drift
and smaller jerk. This checks simultaneous digit contact and load support
on each evaluated frame. Keep the earlier candidate on an exact tie.

Run the first grasp and its normal pass. If the better result still has
a proximity, digit or support miss and the arm-only solve recorded a
residual above 2 mm, allow one alternative search from the same IK parent.
Use the existing centered or balanced alternative, with its normal pass.
Choose the best of at most four complete trajectories.

Placement still requires residual evidence. A single-hand shift needs a
remaining torso-stage residual above 2 mm. A bimanual shift uses late grasp
failures and residual above 1 cm. Existing displacement bounds, rigid
collision checks, fixed object references and foot checks remain active.
No frame segments are spliced between branches.

The change is confined to trial eligibility and selection. The optimizer
losses, object fit, collision tolerance, contact thresholds and inference
are unchanged. All numerical candidates and decisions are saved. This
rule prioritizes supported contact. Drift and fidelity still require
inspection when that count improves.

## Artifacts and validation

The revised test completed on all six clips. The first grasp and normal
proposal NPZs matched the original unified run byte for byte for every
clip. This isolates the change to branch eligibility and selection.

| Clip | Original unified static frames | Revised static frames | Original unified p95 drift, mm | Revised p95 drift, mm |
|---|---:|---:|---:|---:|
| 01 | 54 | 55 | 10.01 | 4.52 |
| 02 | 46 | 47 | 17.60 | 14.58 |
| 03 | 88 | 88 | 93.69 | 93.69 |
| 04 | 97 | 106 | 93.84 | 31.56 |
| 05 | 107 | 113 | 17.17 | 16.54 |
| 06 | 111 | 118 | 20.57 | 3.03 |

Static support increased from 503/543 (92.6%) to 527/543 (97.1%).
The approved historical selection passed 510/543 (93.9%). The revised
bundle passed digit proximity on 542/543 frames, compared with 543/543
for the first unified run and 539/543 for the approved selection.
All selected outputs had zero detected robot penetrations and zero
joint-limit excess.

The rule kept the first grasp on clip01 and the retry grasp on clip05
after their normal proposals lost support. Clip03 kept its first normal
pass. The other three selected the normal pass of the retry. These
decisions came from the shared metrics without clip IDs in the selector.
The existing geometric shift calculation moved clip04 by 11 cm and
clip06 by about 1.4 cm after their documented reach failures. Clips02
and 05 retried their grasp with zero extra placement shift.

This recovers the aggregate regression while retaining individual gaps.
Clip06 remains three static-support frames below the approved reference.
Clip04 drift is still above its approved 23.99 mm, and clip03 retains
large drift. Contact quality also trades off against jerk. Compared with
the first unified run, clip05 RMS joint jerk increases from 78.31 to
100.13 rad/s³ and clip06 from 97.97 to 118.31 rad/s³. The ranking gives
supported-contact frames priority in these cases. The rule does not
establish grasp dynamics or guarantee improvement on every metric.

The fresh six-clip test ran on six logical CPU cores without a GPU.
The prior full run took at most 335 seconds. The revised run took at most
489 seconds and used one extra branch on four clips. Read each manifest for elapsed times and
the complete ranking, including rejected candidates.

The original run is under `~/kevin/eval_videos/combined_20261224_a` on
Bluesclues. The revised fresh run is `combined_20261224_quality` under the
same root, using source revision `46a1f1c0`. Local copies use the same
directory names under `out/demo_vid/world_motion_20261222`. The approved
manifest is `normal_review/comparison.json` under that local root.

Open `quality_review/index.html` there for approved versus revised,
or `quality_review/previous.html` for original unified versus revised.
`quality_review/study.json` contains all three metric sets. The pages
embed their videos and preserve intermediate stages for inspection.

The runner must use `pipeline.json → result`, which can refer to a grasp
parent or either normal pass. A directory named `final` alone does not
identify the selected trajectory. Each stage retains the original video,
two reconstruction views, three matched timestamps, collision statistics,
continuity and digit diagnostics.

These six clips informed development. They measure whether the mechanism
addresses this regression. They do not establish performance on unseen
videos, balance under physics or trained-policy success.
