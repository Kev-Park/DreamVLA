# Pickup prerequisite: active reconstruction work

The user requires all six retargeted motions to perform the complete video task
before new tracker training. After physical pickup validation and source-video
review, document the general grasp extraction/refinement method and train on the
validated references. This goal is **not complete**. The training launcher remains
blocked. No new pilot or training job has started.

## Test conditions

`tracker_pickup_probe.py` replays the complete root/body reference with native
dynamic fingers and a freely simulated object, gravity and all production scene
collisions. It initializes the object once, never attaches it or scripts its
subsequent state, and introduces no artificial support. Root/body prescription
supplies unmeasured reaction forces: this is a manipulation test under ideal body
tracking, not a free-body balance certificate or trained-policy evaluation.
Actual finger torques and filtered object-to-finger contact forces are recorded.

Each probe runs a zero-correction reference plus seven attributed diagnostic
digit/opposition/timing variants. These variants do not change a policy or its
inputs/rewards. The numerical screen alone cannot approve a motion. Inspect raw
states, native support/contact evidence and the synchronized video, source-camera
and alternate-camera views, including acquisition/lift comparison sheets.

## Evidence and corrections so far

Artifact paths below are relative to
`~/kevin/eval_videos/residual_tracker6_20261227/` on Bluesclues.

- `pickup_full_20261230/`: first complete 48-trial probe. No motion demonstrated
  a satisfactory complete task. Earlier static holds bypassed approach and
  contact acquisition and were insufficient.
- `pickup_strict*_workers_20261230/`: separate unpromoted fitting attempts.
  Independent IK branch changes and acceptance of worsening unconverged window
  steps caused regressions. Adjacent IK states now have rate bounds, local steps
  are bounded and worsening candidates are rejected. Completed fits can be
  polished without repeating fitting. Rejected/obsolete owned diagnostics were
  retired with receipts; their inputs, drafts and logs are preserved.
- `pickup_candidate01_*` and `pickup_candidate03_*`: a geometrically clear floor-
  bottle candidate still failed physics. Its thumb initially had about 40 mm
  separation; contact preservation reduced that gap, but proximity alone did not
  solve the complete pickup. Contact locations/normals now come from attributed
  native grasp states, with tangential freedom along a surface rather than a
  fixed tiny mesh band. Native contact Jacobians agreed with finite differences
  to approximately 2.2e-9 in the tested case.
- `pickup_support_calibrated_20261230/`: an independent correction based on the
  baseline free-object states at 0.9–1.3 seconds, before hand contact. The original
  floor props tilted and shifted on initialization. Corrections are below 3 cm
  and 0.15 rad, fade smoothly back to the independent transport path above the
  initial support, and preserve timing. They do not use grasp success as a fit
  objective. Original object tracks remain intact. Each correction records raw
  hashes, zero measured hand forces and settled speed.
- `pickup_support_check_20261230/`: corrected props moved less than 0.02 mm during
  the separate 0.4-second native support check. Its legacy center raycasts are
  not used as support evidence. Full-trajectory replay remains necessary.
- `pickup_support_review_20261230/`: paired original/corrected support reference
  videos and both ordinary three-time and acquisition/lift sheets. These are
  explicitly labelled kinematic reference previews, not actual pickups.
- `pickup_calibrated_workers_20261230/`: support-aligned fits with native grasp
  contact evidence. Clips03/06 passed the geometric/finger-rate staging checks.
  Clips01/02/04 still needed localized fixes; clip05 remained under refinement.
- `pickup_candidate04_physics_20261230/`: clip06 with zero digit correction
  physically lifted the crate by about 0.717 m, with approximately 1–4 cm object
  position error through most transport. It dropped during placement after
  about 7 seconds. This is a partial pickup/carry result, **not a full-task pass**.
  Clip03 still failed pickup. Extra closure did not improve these cases.

The remaining geometric obstructions were identified rather than treated as
noise: clip01's object touches the frozen opposite shoulder at the end; clip04's
torso clips the table by about 0.26 mm; clip02 has a collision at an eighth-frame
sample omitted by the optimizer's quarter-frame cuts. The hierarchy now frees
only collision-blocking passive joints with strong retention penalties, keeps
legs/feet fixed, and includes the actually observed unsafe interpolation times.
Constant XY body placement remains conditional on documented fixed-root failure;
its displacement and genealogy are preserved explicitly.

## Destination support investigation

Clip06's tabletop remained a thin convex mesh while the other five tabletops
were cubes. Its displayed bounds and collision-enabled flag did not establish
native support. `primitive_collider_repair.py` recognizes eight-corner cuboids in
arbitrary local bases, preserves transforms/materials and records vertex error.
`pickup_primitives_v2_20261230/` holds independent replacement room assets, with
the clip06 tabletop matching to approximately 1.1 micrometres. Other recognized
room parts have bounded numerical conversion errors recorded in the report.
Visual room assets remain the original parametric reconstruction.

`pickup_table_drop_old_20261230/` and `pickup_table_drop_new_20261230/` compare
gravity-only destination support with the robot moved away. Objects are placed
once above the final reference pose; this fixture is **not a pickup**. Interpret
table support only for clips whose task ends on the table. Compare these receipts
before attributing the placement failure to the collider, then rerun the same
complete pickup against the corrected native geometry.

## Continuation

Latest code is on the existing `demo-reconstruction` branch. All edits and
commits are local; Bluesclues fetches that branch and fast-forwards. Data/model
parents are preserved. Only owned diagnostics may be retired after checking
their current process identity and purpose. Follow EMBER's full-account CPU/GPU
limits and native Windows SSH transport.

Use `prepare_pickup_candidate.py` to stage completed geometric workers against
their exact parent; it keeps mass metadata consistent. Support-calibrated seeds
are built by `seed_workers_from_reference.py` so old object tracks cannot be
silently paired with new references. `prepare_pickup_probe.py` and
`prepare_pickup_review.py` prepare attributed physics and review data. The one
local review page remains `EMBER/out/reports/dashboard.html`; copy results,
verify hashes/frame counts/projection checks, then index prepared proxies.

Remaining work: establish complete pickup/transport/placement where shown, for
all six clips; preserve three-panel parent/candidate comparisons and collision,
continuity, actuator and contact evidence; write the final task-agnostic method;
replace the temporary launcher hold with verified asset/reference-bound passing
evidence; and only then run the unchanged approved tracker training recipe.
