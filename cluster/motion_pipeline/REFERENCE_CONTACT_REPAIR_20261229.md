# Six-motion reference and grasp investigation

This investigation follows the December 29 user report of motion 1 tipping the
object, slipping reference feet, and missing grasps. Original references and both
5000-update policies are preserved. No new policy training has been launched.
All candidates are unpromoted until fidelity, collision, continuity and native
execution checks are reviewed. A kinematic collision pass is not an execution
certificate.

## Findings

The old reference checks were incomplete: they did not enforce planted support,
verify native joint-frame agreement, or validate the entire grasp approach and
support transfer under native actuator dynamics. The earlier static wrench test
also projected sub-millimeter gaps into contacts, assumed up to 50 N per hand and
tested moving-object frames. Those assumptions were too optimistic to establish
that the commanded hand could realize the synthesized grasp.

### Motion 1

In the original reconstruction model, the reference retreats and reapproaches around 2.5–3.0 seconds and
has an overhand approach rather than the source's smoother side approach. The
index comes within 2 mm at 3.1667 s, the thumb at 3.7667 s and the middle finger at
3.8667 s. This leaves approximately 0.6 s of one-sided proximity before thumb
opposition. That is a plausible tipping mechanism, not a demonstrated causal
explanation of a trained-policy rollout. The reference needs approach and
support-transfer validation, not just a final near-contact pose.

### Support

Original maximum ankle XY displacements from their initial positions:

| Clip | Left (cm) | Right (cm) |
|---|---:|---:|
| 01 | 5.77 | 5.91 |
| 02 | 3.62 | 3.40 |
| 03 | 4.24 | 5.37 |
| 04 | 5.16 | 6.90 |
| 05 | 4.37 | 6.94 |
| 06 | 9.09 | 4.59 |

These are stationary manipulation references, but some inferred supported-foot
speeds reach 0.8874 m/s. Original enabled-geometry checks at 30 Hz and 240 Hz had
no penetrations above 1 micrometer; they did not rule out slip or unstable support.

### Native model agreement

The reconstruction/legacy URDF shoulder origins use local Z = 0.23778 m; native
Isaac USD uses 0.247779995 m. Identical joint angles therefore produce approximately
10 mm wrist/finger discrepancies. A checksum-bound audit of native joint frames
now supplies reconstruction FK and the reference/actual keypoint chain for newly
calibrated manifests. Maximum calibrated link-position discrepancy is
0.0000096593 m across 1320 recorded body/pose comparisons. Old manifests retain
their old interpretation; this does not silently reinterpret saved experiments.

An initial 14.6 mm thumb-box discrepancy was a USD bounding-box measurement
artifact and is explicitly excluded. Direct collision-primitive measurements
show matching thumb centers, half sizes and orientation. No thumb collider was
changed to compensate for that erroneous observation.

## Repair implementation

`repair_reference_support.py` finds the actual floor under the complete sole
footprint, including floor seams. It anchors foot frames, fits bounded pelvis
translation and leg IK, and restores world wrist targets. Room, camera, object
trajectory, root orientation and source clock are fixed. Every root displacement
and source checksum is recorded. Old candidates remain attributable rather than
being overwritten.

`coupled_support_clearance.py` jointly optimizes bounded pelvis translation,
body joints and fingers. Source wrists and finger shapes are soft targets;
all enabled contact pairs remain active. The sparse whole-trajectory objective
includes neighboring-frame and interpolated-contact terms. Candidates are scanned
at 240 Hz because passing only the stored 30 Hz poses missed interpolated
penetrations. The latest clearance target is 0.15 mm; a prior 2 mm target at
articulated self-contact pairs induced competing corrections.

Continuity must be checked independently. Earlier candidates removed slip and
sampled penetrations but introduced large angular rates, including 38.7 rad/s
in a thumb. They are rejected for promotion. The latest solver permits small
finger corrections, regularizes temporal derivatives against the source and
penalizes body rates above 7.5 rad/s, finger rates above 2.8 rad/s, and accelerations
above 240/85 rad/s² respectively, leaving headroom below the screening limits.
These are optimization penalties, not hard
dynamic constraints or a promise that an actuator can track the trajectory.
Reports retain the measured maxima and candidate/parent differences.

The selected final candidate is `support_candidate_final_20261229`. Clips 01–04
come from `support_continuity_workers`; clips 05–06 use the further bounded
`support_polish_workers` pass. Every clip passes the reported sub-millimeter
foot-drift, 240 Hz penetration, 8 rad/s joint-speed and 250 rad/s² acceleration
screens. Selection is not promotion into policy training.

| Clip | Maximum foot drift (mm) | Peak joint speed (rad/s) | Peak joint acceleration (rad/s²) | Maximum task-wrist change in grasp interval (mm) | Maximum root translation change (cm) |
|---|---:|---:|---:|---:|---:|
| 01 | 0.028 | 4.186 | 46.928 | 0.321 | 1.741 |
| 02 | 0.020 | 3.407 | 43.213 | 0.212 | 1.659 |
| 03 | 0.023 | 4.140 | 42.535 | 0.674 | 4.700 |
| 04 | 0.610 | 3.629 | 37.113 | 1.435 | 5.914 |
| 05 | 0.027 | 4.050 | 47.608 | 1.170 | 1.219 |
| 06 | 0.028 | 7.555 | 110.057 | 3.484 | 1.239 |

All six have zero detected penetration above 1 micrometer in the 240 Hz scan.
Reported wrist changes compare against the original reconstruction's world wrist
positions, not ground-truth human joints. Root changes are bounded trajectory
adaptations, primarily support-height/stance corrections; they are explicitly
recorded rather than silently changing the scene or independent object track.
Foot anchors do not establish frictional balance, actuator feasibility or grasp
retention. Separate native execution is still required.

The independent hand-gap audit prevents misinterpreting the support fix as a
grasp fix. During the declared grasp intervals, all three right-hand digits stay
within 2 mm in all sampled frames of clips 01–04. Two-handed clips retain gaps:
clip 05 left-hand coverage is 87.4%; clip 06 is 90.9% left / 94.8% right. Clip 06's
worst left-digit gap increases from 5.58 to 15.38 mm despite a small wrist change,
because finger temporal smoothing changes the approach/contact transition.
This is an explicit grasp regression and blocks promotion of the complete
candidate. See `grasp_gap_comparison.json`, which measures proximity, not force
contact. Do not conceal it behind the passing support/collision screens.
Soft rate penalties also are not actuator certification: clip 03's peak finger
target rate is 3.024 rad/s, slightly above the native 3 rad/s setting. The final
report's aggregate 8 rad/s screen must not be mistaken for a per-actuator check.

## Native hand-isolation fixtures

`tracker_grasp_fixture.py` preserves the production hand controller while probing
closure offsets of 0, 0.05, 0.10 and 0.20 rad. The latest static fixture prescribes
root/body motion, leaves fingers and object dynamic, disables non-hand/room
colliders, preloads on a physical kinematic support for 0.3 s, then withdraws that
support. The object is initialized once; its pose/velocity is not overwritten
after initialization. A global floor catches drops. A deliberate collision-part
overlap positive control confirms native hand/object contact response, but its
large transient force is not evidence of a usable grasp.

The original-joint-trajectory control keeps all source joint arrays unchanged,
adds explicit native-frame calibration for interpretation, and uses the same
scene/masses/controller. Maximum object drop during its free phase (cm):

| Clip | Reference command | +0.05 rad | +0.10 rad | +0.20 rad |
|---|---:|---:|---:|---:|
| 01 | 75.75 | 66.58 | 70.40 | 11.17 |
| 02 | 64.80 | 66.19 | 69.66 | 66.95 |
| 03 | 53.34 | 45.31 | 8.88 | 2.23 |
| 04 | 60.05 | 60.05 | 52.32 | 51.66 |
| 05 | 40.19 | 40.19 | 40.19 | 40.19 |
| 06 | 52.20 | 52.20 | 52.20 | 49.51 |

The earlier probe used the native-calibrated v8 support-repair seed, whose joint
arrays differ from the original. Its results are retained separately and must
not be substituted for the original-reference control above. Their difference
is not a single-factor ablation of the shoulder calibration:

| Clip | Reference command | +0.05 rad | +0.10 rad | +0.20 rad |
|---|---:|---:|---:|---:|
| 01 | 81.80 | 78.91 | 67.92 | 1.46 |
| 02 | 65.68 | 77.34 | 70.14 | 66.02 |
| 03 | 53.34 | 45.22 | 7.20 | 4.96 |
| 04 | 60.12 | 60.12 | 1.78 | 0.87 |
| 05 | 40.19 | 40.19 | 40.19 | 40.19 |
| 06 | 52.20 | 52.20 | 52.20 | 52.20 |

Both sets are controlled mechanical diagnostics, not trained-policy success rates.
Four uniform closure offsets do not prove infeasibility of all per-digit/wrist
commands, or that the hands cannot grasp these objects.
Preload helps some bottle configurations but does not provide general retention.
These historical probes used masses of 0.76–1.12 kg for bottles and 4.01/4.13 kg
for crates. The later user-authorized estimates below are a separate physics
revision. Production rewards, observation layout, actor outputs and actuation law
have not been changed by these probes.

The earlier moving-body fixture also failed to reproduce intended lifts, but it
predates native FK calibration and is not used as the definitive result. An
earlier static fixture had ambiguous pair filtering and is excluded from causal
claims. The retained positive-control/preload fixture avoids that ambiguity.

## What is still needed for grasps

Use native-model geometry to synthesize opposing contacts with plausible pad
normals, aperture and closure timing. Validate actuator-limited finger torques
and frictional support of the actual object wrench, then simulate the complete
approach, preload, lift and hold. Wrist proximity and static wrench closure alone
are insufficient. A separate PD command preload may be useful, but changing the
production actuation law, inputs, architecture or reward requires user review.
Do not attempt to resolve these problems just by increasing tracking reward or
running longer training on infeasible references.

## Artifacts and provenance

Remote artifact root: `~/kevin/eval_videos/residual_tracker6_20261227/` on Bluesclues.
Local copies: `EMBER/out/demo_vid/residual_tracker6_20261227/`.
The authoritative parent snapshot downloaded for this investigation is
`references_parent_20261229/`, manifest SHA-256
`dcd5360f2eb60383a37df17167f78687621bba1bc513f56de0a557c134e305d6`.
The older local `references/` preparation copy is preserved but is not this
parent. The corrected physics bundle records the same authoritative manifest
hash. Local integrity checks bind all six candidate/state pairs to that parent.

| Path under artifact root | Contents |
|---|---|
| `references/` | Immutable original six-reference manifest and trajectories |
| `contact_audit_v2_20261229/` | Per-frame original/reference and recorded-policy geometric measurements |
| `fk_audit_v2_20261229/kinematics/` | Native joint-frame and link-transform audit |
| `calibrated_fk_verification.json` | Independent calibrated FK agreement |
| `support_*workers/` | Attributed independent optimization attempts, receipts and audits |
| `support_continuity_workers/` | Latest candidate workers with finger/continuity corrections |
| `support_polish_workers/` | Additional bounded clearance/rate pass for clips 05–06 |
| `support_candidate_final_20261229/` | Selected six-clip candidate, immutable-parent provenance and numerical gates |
| `support_review_final/` | Final parent/candidate three-panel videos and three-time sheets |
| `support_final_contact_audit/` | Per-frame candidate hand gaps, support and enabled-contact measurements |
| `support_candidate_v8_20261229/` | Earlier merged diagnostic seed; not accepted |
| `support_review_v8/` | Parent/candidate source + source-camera + alternate-camera videos and three-time sheets |
| `grasp_preload_20261229/grasp/` | 24 native static hand-isolation cases, raw states and numerical results |
| `grasp_preload_review/` | Reference-command/+0.20-rad comparisons; original source frame deliberately held |
| `original_native_grasp_assets/` | Original joint arrays linked without modification; explicit native frame calibration and diagnostic bundle |
| `grasp_preload_original_native_20261229/` | 24 original-joint-trajectory controls, native raw states and review-state receipts |
| `grasp_original_review/` | Original-joint control videos with frozen source frame and reference-command/+0.20-rad comparison |

The single local review page is `EMBER/out/reports/dashboard.html`. Run notes and
artifact links distinguish reference replay, isolated mechanics and policy
evaluation. All displayed video/proxy checksums, frame counts and camera checks
are verified locally. Reconstruction may be visually assessed by the agent;
trained-policy behavior and task success remain for user review.

No candidate is automatically routed into training. Promotion requires full
parent/candidate comparisons, quantitative collision/support/continuity reports,
explicit limitations and a separate native execution assessment.

## Follow-up: contact preservation and authorized mass estimates

The user instructed "Estimate them" for prop masses. Matching visible props now
share the following nominal estimates across clips. These are appearance-informed
assumptions, not measurements or inferred fill levels:

| Prop | Clips | Nominal mass | Plausible range | Assumption |
|---|---|---:|---:|---|
| Blue insulated bottle | 01–04 | 0.7 kg | 0.35–1.1 kg | Approximately 0.35 kg empty bottle plus 0.35 L water |
| Loaded plastic crate | 05–06 | 2.0 kg | 1.0–3.5 kg | Approximately 1.2 kg crate plus 0.8 kg contents |

Comparable empty bottles weigh approximately
[320 g](https://www.myspottle.com/en-us/products/insulated-stainless-steel-water-bottle-750ml-24oz)
to [0.95 lb](https://www.stanley1913.com/products/the-vitalize-tempo-bottle-24-oz).
A comparable [13 × 13 × 11 inch crate](https://dacocorp.com/product/16-quart-plastic-milk-crate/)
has a reported tare of 3.2 lb. The specific video props and contents are not
identified; these examples support scale only. Do not tune the mass to obtain a
successful grasp. Check uncertainty endpoints before drawing robustness claims.

`scenes_mass_estimates_20261229/` contains independent object USD files,
`bundle.json`, linked reference trajectories and `mass_estimates.json`. Diagonal
inertia scales proportionally with mass; geometry, center of mass, friction,
source clock and reference object trajectories are unchanged. Old assets and
results remain intact. Nominal-mass diagnostics must not be pooled with the old
mass regime as one experiment. A local copy of the estimate/provenance JSON is
under the same artifact-relative directory.

The earlier support candidate had a 15.4 mm left-finger gap regression in clip06
and a slightly excessive finger speed in clip03. The new
`support_contact_candidate_20261229` replaces just those two clips using
`contact_preserving_refinement.py`, preserving root, waist, legs and inactive
arms. Maximum required-digit gap is approximately 1.00 mm in clip03 and 1.04 mm
in clip06, with maximum finger speed approximately 2.601 rad/s. The merged
candidate passes its foot-support, finger-rate and 240 Hz interpolation collision
screens. This establishes geometric reference quality, not force closure or
dynamic execution. Its parent is the preceding support candidate, not the raw
JOSH trajectory. The `support_contact_review` videos and three-time sheets compare
both candidates to the source video from two reconstruction cameras. Inspection
of clips03/06 found the same overall reach/lift semantics; small finger changes
cannot be certified by the wide-view images alone.

Native hand geometry was independently compared using transformed mesh vertices
and primitive dimensions in `native_hand_shape_audit.json`. All sixteen audited
wrist/finger bodies agree with the calibrated optimization model to the reported
precision. This avoids the earlier bounding-box-cache artifact; it does not
certify PhysX contact forces or full-body execution.

The nominal-mass `nominal_digit_search` found isolated holding commands for all
four bottles. The crate trials still exhibit substantial translation/rotation
or instability. Template and registered-wrist searches are retained separately,
including invalid-geometry fallbacks. An invalid requested geometry cannot be
accepted because its fallback happened to hold the object. All these tests
prescribe the body pose and isolate hand/object physics, disable non-hand/room
collisions, withdraw a temporary support and leave the fingers/object dynamic.
They are neither policy evaluations nor full approach/lift validations. Separate
14-joint command and static wrench proposals did not establish reliable general
retention; the production six-channel hand residual remains unchanged.

Motion01 is also being revised at the trajectory level. An early dense-prior
initialization had approximately 30 mm of bottle penetration during approach,
so it is rejected as a physical reference. `motion01_swept_targets` uses a
collision-checked open-hand aperture, an object-relative side-grip proposal and
a distance-field projection of the dense wrist approach. Its aperture clears a
33-sample straight insertion sweep by 2.79 mm; the workspace projection changes
50 approach frames by at most 13.26 cm. This sizable adjustment requires explicit
source-video semantic review. It is a target/initialization artifact only;
`accepted` is false. The object trajectory and supported root/feet are fixed.
The bounded `motion_grip_swept_workers/clip01` solve must still pass the complete
collision/continuity checks and parent/candidate visual comparison. The source
side-grip was discovered under the old mass regime, so it also needs complete
nominal-mass approach/lift validation before promotion. No retraining has started.
