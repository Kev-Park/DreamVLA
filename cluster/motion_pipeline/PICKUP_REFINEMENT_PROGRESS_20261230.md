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

## Destination support investigation ? corrected attribution

The broad `pickup_primitives_v2_20261230` conversion did **not** replace clip06's
actual tabletop. The first gravity-drop comparison caught the object on the
underframe and was not evidence of tabletop support. That interpretation was
rejected; those assets and reports remain preserved, unpromoted.

`pickup_table_only_v2_20261230` changes exactly clip06's `/Asset/Geom_0300` to a
USD Cube, preserving its transform and vertices within 0.15 micrometres. No other
collider changes. `pickup_table_only_drop_20261230` verifies actual table-height
support. `pickup_table_only_full_20261230` and `pickup_native_contact_20261230`
then repeat the unchanged full motion: zero extra hand command can pick up,
carry and place the crate. The latter trial lifts 0.71723 m versus 0.71678 m in
the reference, has 97.88% required-hand contact during unsupported carry, mean
carry error 1.54 cm and final error 1.63 cm, with a stable supported finish.

**This is not an approved motion.** Geometry reports find substantial hand and
hip overlap in the measured trial; source comparison also finds an overlong
hold and missing arm withdrawal. Native mesh auditing shows that hips have no
enabled native collision shapes, so zero measured hip force cannot establish
visual clearance. Hand collision geometry does match the planning meshes. Some
repeated trials with identical controls fail: contact is fragile. A single
successful trace is insufficient. Preserve and review repeated trials, geometry,
actuator limits, source fidelity and the complete release, not just object error.

## Current refinement fronts

- `pickup_hierarchy_polish_workers_20261230`: clips01/02/04 have clear nominal
  geometry after conditional passive-arm/waist repair and exact unsafe subframe
  cuts. Their native pickups still fail; nominal clearance is not acquisition.
- `pickup_supported_reach_20261230`: clip03's measured downward wrist deficit
  motivates a smooth root lowering of at most 5.54 cm. Leg IK preserves planted
  feet (approximately 2e-8 m drift). This is an unpromoted seed requiring arm and
  contact fitting, not a solved trajectory.
- `pickup_support_consistent_20261230`: replaces the earlier height-faded object
  calibration with one constant object-frame correction. The original rotations
  were constant priors, not measured motion. Explicitly rebased bodies are in
  `pickup_consistent_rebased_20261230`; refits are under
  `pickup_consistent_workers_20261230`. Unrefitted rebases fail native tests.
- `pickup_complete_search_20261230`: four bounded full-replay control-search
  rounds, 192 complete trials. No promotion. No production controller, policy
  interface, reward, mass or gain changes.
- `pickup_lag_control_20261230`: diagnostic future-reference compensation stays
  within the existing six closure axes and their 0.25-rad range. It has not
  solved the pickups. Virtual PD commands remain distinct from physical poses.
- `pickup_transferred_grip05_v2_20261230`: object-relative contact hypothesis
  from a recorded clip06 carry, refitted on clip05 geometry. Only the grip
  transfers; clip05 keeps its own path/timing and must pass its own full replay.
- `pickup_release_metadata_20261230`: direct source review puts clip06's supported
  touchdown near 6.87 s, hand opening around 7.2?7.53 s, withdrawal around 7.87 s,
  and neutral posture by 8.2 s. The release candidate opens before retreat and
  restores the raw source-retargeted neutral arm, with full collision/rate checks.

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


## Subsequent native checks and bounded refinement

No motion is yet promoted and training remains held. Clip01 has one native
full pickup passing the numerical mechanical screen with existing six closure
axes (mean carry error 2.015 cm, final 2.264 cm, unwanted penetration 0.646 mm).
Only two of eight repeats stayed near the reference, so this is fragile evidence.
Clip06 hook-pattern repeats achieved full height in five of eight copies, with
placement drift in several. Keep all copies; do not select only a successful one.
The exact old zero-control reproduction is separate and did not repeat reliably.

Earlier whole-clip initialization could change safe grasp phases. New targeted
refinement locks all poses outside the declared revision interval bitwise and
fixes root/legs; dense raw-retargeted withdrawal paths replace straight segments
through the object. Compact smooth correction modes, local pair pruning and
topological controllability separate editable contacts from real lower-body
blockers. Immutable contacts remain in the full independent rejection audit;
they must be routed to the appropriate hierarchy layer, never filtered out.

New compute uses immutable detached source exports (no new branches) to avoid
late imports drifting when the shared development checkout fast-forwards.
Unfinished window snapshots can be exported with independent hashes as seeds;
export completion is explicitly distinct from optimizer/pickup acceptance.

Clip03 supported leg repair preserves planted feet within 0.13 mm while
resolving a real pelvis/hip mesh intersection. Its changed root still requires
arm/contact refitting. Native absence of a hip collider is not visual clearance.
Virtual ankle-marker adjacency exclusions are separately attributed to shapes
absent from the native articulation; real CAD contacts remain enabled.


## Geometry registration, acquisition and preservation follow-up

Still **zero of six promoted**; no new tracker training. The single successful
Clip02 diagnostic with extra thumb opposition remains distinct from a tested
production-compatible reference. Materializing/polishing it did not establish a
repeatable unsupported pickup. In particular the hybrid polished case
`clip02_profile3_iteration0.npz` passed the cheap height/contact screen but failed
the independent support audit: only 0.1196 of the intended unsupported carry was
actually unsupported. Do not report that case as a successful pickup. Its mean
carry error was 3.18 cm and final error 3.73 cm; low position error hid table support.

The new object-relative transfer registers measured geometry centers, not raw
body origins (the bottle origins differ by centimeters). It refits fingers over
the actual native/MuJoCo limit intersection and chooses dominant load-bearing
digits from attributed native force filters. It transfers neither path nor time.
`pickup_load_pinch_bank_v2_20261230` contains target-specific hypotheses for
Clips01/03/04 from the original Clip02 full-carry trial, not approved target grasps.

The initial new Clip03 grip fit had clear nominal geometry but failed acquisition:
one finger touched/pushed the bottle before opposing thumb contact. Restored
open-approach projection is explicitly applied only before wrist arrival; loaded
targets are asserted bitwise unchanged. It was incorrect to describe this radial
clearance projection as an arm-reach projection. Clip03's revised candidate then
had transport-time bottle/hip obstructions requiring another hierarchy pass.
The open-approach workers for Clips01/04 have zero nominal 240 Hz penetration;
fresh tests are `pickup_open_approach_native_v5_20261230`, pending final audit.

Clip05's new hypothesis uses geometry registration and a measured Clip06 carry;
the donor's failed whole-motion clearance/release audit stays explicit. Source
review of Clip05 shows supported hand opening at about 8.667 s, hands off at
9.0 s and neutral return around 9.4 s. `pickup_crate05_release_seed_20261230`
records those annotations; `pickup_load_crate05_workers_v2_20261230` is unapproved.

`cartesian_body_clearance.py` preserves an existing carry's physical fingers and
world wrists while repairing the body obstruction, and frees the separately
annotated release. Obsolete earlier attempts and their abort receipts remain.
`pickup_release06_cartesian_workers_v4_20261230` is the current unapproved attempt.
The placement screen now includes fractional-time witnesses and evaluates the
proposed root, with fixed-world grippers in its geometric screening query. Native
physics is unchanged. Fresh whole-motion replay and paired video are mandatory.

Candidate composition now verifies the complete chain of initialization states
back to the exact paired parent before accumulating prior documented passive-arm
freedoms. Hash differences caused solely by state export serialization may use
exact equality of time, qpos, object pose and joint-name arrays. No coordinate
tolerance or blanket joint permission was introduced.

Review dashboard: `EMBER/out/reports/dashboard.html`, 38 indexed runs after the
latest pull, including paired three-panel/three-time geometric views for
Clips03/04/05. These views animate the object reference and do not prove pickup.

## Current continuation, 2026-12-30 (updated)

The goal remains incomplete and training is unconditionally blocked. All paths
below are under the remote artifact root stated above. Local evidence receipts
are in `EMBER/out/demo_vid/residual_tracker6_20261227/`; the dashboard indexes 46
paired runs / 146 clips. These include failed candidates, not 46 approvals.

| Clip | Best full-motion evidence | Remaining work |
| --- | --- | --- |
| 01 | Original `pickup_tracking_candidate01_physics_20261230`, case5; current audit `pickup_original01_current_audit_20261230` passes, final error 2.264cm, unwanted overlap 0.646mm; visual comparison checked | Preserve original passing reference; repeatability is limited |
| 02 | `pickup_measured02_approach_native_v3_20261230`, case5; detailed audit passes, unsupported/contact/near-reference fractions 1.0, final error 1.630cm, unwanted 0.675mm / hand-object 0.928mm; paired native video checked | Preserve carry from frame120 exactly |
| 03 | `pickup_held_grip03_cleared_native_20261230`, case6; `pickup_held_grip03_cleared_audit_20261230` passes, unsupported/contact/near-reference 1.0, final 2.973cm, unwanted 0.051mm / hand-object 0.280mm; full native playback and three-time comparison checked | Local `clip03_pickup_evidence.json` records the feasible trial; no all-six approval |
| 04 | `pickup_held_grip04_early_native_20261230`: seven of eight replays complete the pickup; selected case4 final 3.272cm, hand-object 0.654mm | Audit still rejects 6.681mm bottle/right-hip-roll intersection. Fresh correlated error scenario and supported-body worker are running; do not promote |
| 05 | Six-axis isolated static hold `pickup_safe_physical_grip05_six_static_20261230`: retained 1.0, drop 2.888mm, sampled hand overlap 2.722mm. No extra opposition actions | Full-motion fit `pickup_safe_six_grip05_motion_workers_20261230` is running. Prior collision-clear crouch candidate failed all native pickups; old partial hook donor had unsafe penetration and is rejected |
| 06 | `pickup_loaded_clearance06_rate_restore_workers_20261230` has zero nominal 240Hz overlap with repaired finger rates | Fresh `pickup_loaded_clearance06_rate_native_20261230` failed acquisition in all eight trials; rejected. A safe measured loaded grip is being isolated/retested in `pickup_safe_loaded_grip06_static_20261230` before refitting approach/carry/release |

Current loaded-grasp body corrections preserve physical fingers and wrist frames
while shifting the supported torso and solving planted-leg IK. A hard Cartesian
arm/waist QP permits redundant joint motion instead of freezing the whole arm.
The wrist preservation interval includes visible object transport when the old
proximity annotation starts too late. Native replay remains authoritative:
nominal collision clearance alone does not establish acquisition or retention.

The Clip06 rate repair exposed a general solver bug: a 0.44rad seed jump cannot
satisfy a 2.6rad/s velocity limit inside fixed +/-0.12rad step bounds. Restoration
bounds now expand from measured velocity excess while joint/rate/geometry checks
remain unchanged. Prefix-only edit boundaries must also be explicitly retired
when expanding to a complete approach repair. Do not reuse a stale parent-bound
native error scenario as approval of a changed reference.

`bank_native_static_grasp.py` separates measured physical posture from motor
preload and projects the latter into the existing six closure axes. Diagnostic
opposition is baked only once; a fresh six-axis native retest is mandatory.
Bimanual hooks may have one load-bearing digit per hand, provided actual contact,
retention and geometry are verified; a forced extra finger can select the wrong
rail face. Static fixtures never qualify the complete task.

All native probes prescribe the root/body and simulate native fingers plus a free
object. They are ideal-body-tracking manipulation tests, not free-body balance,
robustness, trained-policy success, or real-robot executability certificates.
No action dimensions, policy inputs, rewards, actuator gains or object masses
were changed. Training recipe remains the accepted one after all-six promotion.
