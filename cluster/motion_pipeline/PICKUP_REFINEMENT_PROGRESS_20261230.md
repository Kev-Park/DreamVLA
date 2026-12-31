# Pickup prerequisite: active reconstruction work

The user requires all six retargeted motions to perform the complete video task
before new tracker training. After physical pickup validation and source-video
review, document the general grasp extraction/refinement method and train on the
validated references. This goal is **not complete**. The training launcher remains
blocked. No new pilot or training job has started.

## Latest continuation: four witnesses; full crate task remains mechanically unsafe

The latest bounded wrist/object projection preserves the complete floor pickup
and table placement for selected Clip05/06 trials. Dense200-Hz audits pass their
task screens but fail mechanics: Clip05case0 has18.87mm hand/object and2.05mm
unwanted overlap; Clip06case31 has10.69mm hand/object and0.94mm unwanted overlap.
Native SDK hand-depth peaks are19.43mm/11.54mm. Both paired actual-state videos,
three-time/contact/release sheets and audits are local and indexed in
`out/reports/dashboard.html`. Agent inspection preserves the visible source task
ordering and later withdrawal, but does not approve either motion.

The unsupported-transport isolated assay found bounded fourteen-motor offsets
with retention0.989/1.0 and sampled hand depth2.30/1.09mm. Transferring those small
changes over acquisition/load-timing banks did not qualify the full task. A
measured static posture/drive therefore remains only a grip hypothesis.

Close-up replay of cleared rim candidates exposed fingers extending during the
unloaded dwell when given inherited loaded counter-opening commands. The source
grip's nearby upright-post contacts differ from supporting the horizontal rim;
the post is in the side-wall lattice and is not necessarily a corner. New fits
select lower rim and opposing thumb surfaces and keep competing upright contacts
clear. Equal-pressure/gravity-share commands still failed native retention. A
three-digit fit could not supply the intended right index contact and was not
adopted. Current candidates retain the feasible digits and allocate a complete
static friction-cone wrench, including moments, before fresh native load tests.
This static calculation does not establish dynamic retention. Native object
normal-contact force and velocity telemetry now supports diagnosis; SDK normal
force is not total force including tangential friction.

The user approved the physical-finger reward recommendation on2026-12-30. Commit
`3b6322da` adds `finger_physical_pos`, with an exact legacy motor-channel fallback,
and uses it only in the hand reward. Hand/object weights remain1/2; observations,
motor actuation and policy actions stay unchanged. Two focused real-Torch tests
passed on Bluesclues. This deliberate reward-target change applies to eventual
new training; no training or pilot has started.

## Earlier continuation: four zero-residual bottle witnesses; crates unresolved

The exact legacy hand proposals were baked into fourteen motor-reference
trajectories and replayed with all eight extra controls zero. The new probe also
flushes prescribed articulation FK before collision solving and saves native
minimum contact separations per robot-body filter. Independent geometry is now
checked at every saved200Hz physics state. Native mass, gravity, gains, limits,
geometry and policy architecture/rewards were unchanged.

The composite `pickup_zero_residual_preview_20261230` is explicitly unqualified:
its crate references are placeholders. Fresh
`pickup_zero_terminal_hold_native_20261230` trials include a two-second unchanged
terminal hold. Dense audits `pickup_two_second01_audit_20261230` through
`pickup_two_second04_audit_20261230` pass both task and mechanical screens for
cases14,0,18,14 respectively. These are individual feasibility witnesses, not
population success rates. Exact paired renders are being assembled; training
remains blocked until all six and their visual evidence qualify.

SDK measurements confirm the crate intersections are real: source Clip05
case14 has24.57mm native depth versus23.13mm independent geometry. Clip06's
leveled-support case1 still has12.83mm native hand/object depth. Neither is
approved. Authored hand colliders use convexHull; no compliant/rest-offset
override or frame discrepancy explaining these depths was found. Native FK and
the independent geometry agree to about13.6micrometers in the checked trace.

Clip06's original final object reference is tilted4.515degrees over a horizontal
table, while its start and the settled native object are essentially level.
`pickup_support_orientation06_stage_v2_20261230` levels the reference support
face over the video-attributed load-transfer interval while preserving heading
and lowest support clearance. Its maximum center correction is14.365mm. It
refits bounded arms/waist, fades wrist coupling during observed opening, and
restores the original later withdrawal exactly. Parent/candidate release sheets
were inspected: the flat support placement is more consistent with the video.
Its physical task trials still fail the contact-depth gate; corrected support
alone is insufficient.

A completed measured-error finger/body fit for Clip05 greatly reduces native
depth but all32 subsequent full-height screens fail, with the best low-depth
trial ending about71cm from its target. It is rejected. This exposes the limits
of carrying a constant finger-lag scenario across a large motor-reference
revision. New bounded inverse-drive workers instead initialize actual physical
fingers, repair before the first unsafe native contact, retain measured pad
proximity after acquisition, and reconstruct motor targets with recorded torque
and the unchanged stiffness/damping. Each is restricted to two window sweeps
before new native measurement. These remain unqualified hypotheses.

## Later continuation: measured failures and isolated load diagnosis

The four two-second bottle witnesses now have complete local paired videos,
three-time/contact sheets and authored visual assessments tied to exact raw,
audit and render checksums. Clip04's passive-arm elevation and modest held-bottle
tilt remain explicitly documented pose-fidelity limitations. These individual
feasibility witnesses do not establish free-body balance or policy robustness.

Both two-sweep inverse-drive contact candidates failed complete pickup. Retaining
full or half of the source saturated-drive command headroom also failed. Fixed-
body finger-only fits and their headroom-preserving native replays failed. The
actual parent/candidate inverse-drive videos and sheets were copied locally and
indexed; their visible dropped crates confirm the negative numerical findings.

The source clock/lead bank and passive-index load-transfer timing bank produced
no qualified crate motion. The latter uses checksum-bound fourteen-motor
reference variants with exact production interpolation; baseline interpolation
parity was zero error. Such variants are diagnostic and explicitly rejected by
the training gate until materialized and independently replayed.

Transport-relation measurements show intended wrists stay within about3.2mm
and1.7degrees of their static object-relative transforms during the correctly
scoped unsupported carry. Actual slipped-object relations differ by roughly
15-16.5mm and up to8.46degrees. The original broader scope accidentally included
withdrawal/support transients; use the v2/v3 reports. Recorded actual/native
wrist acceleration should not be mistaken for noisy intended wrist rotation.

Pre-step FK synchronization remains required, but it alone did not remove
isolated-grip sensitivity: a full repeated search reproduced the old incumbent
raw hashes, while a different eight-repeat cohort gave a much weaker Clip05
retention result. Do not attribute the grip failure solely to the prior flush.

Thumb-only opposed-contact proposals did not outperform the measured baseline.
Opening offsets on the two largest native-depth finger chains likewise yielded
no full-task candidate in either31-proposal bank. Lower collision depth caused
by dropping the crate is not progress. Both full-scene native jobs completed and
released their GPU reservations.

The current bounded experiments separate isolated load capacity from full-task
acquisition/release. The isolated wrist pair follows the source object's
unsupported transport path with a freely simulated object and native mass,
gravity and hand drives. A new local contact fit retains the measured middle-pad
patch while allowing bounded wrist redundancy to reach the opposite rail face
with the thumb. Both Clip05 hands and Clip06's left hand have geometrically
opposing candidates; Clip06's right-hand fit failed and is not installed.
Neither geometric fits nor isolated loading establish a complete pickup.

No gains, object masses, collision geometry, policy I/O or rewards changed.
All-six qualification and tracker training remain incomplete.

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
are in `EMBER/out/demo_vid/residual_tracker6_20261227/`; the dashboard indexes 54
paired runs / 154 clips. These include failed candidates, not 46 approvals.

| Clip | Best full-motion evidence | Remaining work |
| --- | --- | --- |
| 01 | Original `pickup_tracking_candidate01_physics_20261230`, case5; current audit `pickup_original01_current_audit_20261230` passes, final error 2.264cm, unwanted overlap 0.646mm; visual comparison checked | Preserve original passing reference; repeatability is limited |
| 02 | `pickup_measured02_approach_native_v3_20261230`, case5; detailed audit passes, unsupported/contact/near-reference fractions 1.0, final error 1.630cm, unwanted 0.675mm / hand-object 0.928mm; paired native video checked | Preserve carry from frame120 exactly |
| 03 | `pickup_held_grip03_cleared_native_20261230`, case6; `pickup_held_grip03_cleared_audit_20261230` passes, unsupported/contact/near-reference 1.0, final 2.973cm, unwanted 0.051mm / hand-object 0.280mm; full native playback and three-time comparison checked | Local `clip03_pickup_evidence.json` records the feasible trial; no all-six approval |
| 04 | `pickup_held_grip04_passive_final_native_20261230`, case1; `pickup_held_grip04_passive_final_audit_case1_20261230` passes, unwanted0.754mm / hand-object0.647mm; synchronized native playback and parent/candidate three-time/contact sheets reviewed | Local `clip04_pickup_evidence.json`. Seven of eight lifted/held, but only one passed all stability/clearance gates. Task-level fidelity accepted; deeper bend and passive-arm posture differ from the human |
| 05 | `pickup_safe_anchor05_workers_20261230` and `pickup_load_supported_grip05_workers_20261230` are nominally clear or near-clear | Static-grip and unmatched-layout full replays failed acquisition. Safe early supported-contact anchor3.8s, repair starts3.6s; nominal zero but first full replay also failed. A controlled parent/candidate replay now keeps the original GPU9, all eight original control profiles and environment layout |
| 06 | `pickup_safe_anchor06_workers_20261230` has zero nominal overlap; safe unsupported anchor3.4s, repair starts3.2s | Full refits, rebased preload and unmatched-layout stabilization replays failed. Exact source prefix commands/reference arrays match before3.2s, yet physical contacts diverge after2.435s when GPU/layout changes. Controlled parent replay uses original GPU3 and four original profiles; candidate bundle is ready with identical settings |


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


The full replay harness is being checked before attributing further motion
changes. Original Clip06's successful case used24 environments on GPU3; the
unmatched candidate used48 on GPU9. Before3.2s the object reference, finger
controller reference and motor targets are bitwise identical; actual fingers
separate only once contacts begin. There is no Training-tree code change between
these source and current revisions. Preserve identical complete control lists,
profile slots, environment count, GPU and physics assets in paired comparisons.
Do not interpret a changed replay layout as an experimental improvement.

Native early-contact stabilization now distinguishes a supported acquisition
hypothesis from sustained unsupported load-bearing evidence. A supported anchor
must have actual required-hand contact at the anchor and safe geometry; it is not
pickup approval. A loaded anchor additionally needs sustained unsupported/contact
evidence. Both require a fresh complete native replay. A safe anchor must have
less than3mm measured hand/object overlap. Original Clip06's11mm burst occurs at
3.5s, so a repair beginning3.6s was too late and was retired with its data intact.

`materialize_grasp_motor_reference.py` is a labelled, unaccepted data export that
keeps a tested static motor-reference offset distinct from the settled physical
finger pose. Its trials also failed full acquisition and must not be promoted.
It does not change the policy, hand law, rewards or gains. The optional physical
audit channel is used only for geometric visualization. Static retention never
qualifies the approach or task.

The training launcher now calls `pickup_training_gate.validate`: it verifies all
six exact reference files, original native assets and complete raw traces,
mechanical audits and reviewed video identities before any output directory or
GPU reservation. Missing and tampered evidence were tested and correctly reject.
The current all-six evidence bundle does not exist; no training has started.

Controlled replays reproduced the original Clip05 partial carry and Clip06 full
transfer. They rejected both early safe-anchor broad refits: the changed motion
itself loses acquisition even with the original GPU/profile count. A replay-
conditioned finger-only projection preserved Clip06's transfer in some cases,
but independent audits still found deep contacts; Clip05 lost acquisition.

A world-continuous acquired-grasp scaffold preserves the source prefix and
retains wrists in the independent object frame. Arm-only reach errors were
27mm/52mm for Clips05/06. Documented waist escalation reduced these to9mm/0.011mm
without moving the root or feet. Several Clip06 native control settings complete
the transfer, but all audited ones still fail hand/body clearance. Stronger
middle hooks and broader thumb/index closure sweeps did not qualify either box.
These are rejected trials, not completed motions or training inputs.

The collision representation was checked before further tuning: native link
transforms and calibrated audit FK agree to a few micrometers at sampled worst
contacts. Authored native palm/distal-finger hull bounds agree with audit hull
bounds. The empty earlier USD BBoxCache result was a purpose-filter issue
(`guide` meshes), not proof of missing colliders. No physics or audit tolerance
was changed to excuse the failures.

Contact-settling retiming is a new unapproved hypothesis using explicit source-
video clocks. A pause-only Clip05 replay failed. A second candidate follows the
fitted physical approach, then ramps the exact screened static motor preload
during the supported pause, with zero additional actor residual. Its native
tests still failed: Clip05 does not acquire; Clip06 lifts partially then drops.
Both raw traces are retained for three-panel failure analysis. Four earlier
feasible witnesses remain preserved; training stays blocked.

## Native actuation and reach reconciliation

Four earlier clips retain feasible individual trial witnesses. Clips05/06 are
still unqualified; training remains blocked. Native command limits are narrower
than hard URDF ranges, so prospective physical apertures are planned within
the actual native target bounds. Physical grasp posture remains distinct from
PD motor targets, including measured static preload and an attributed damping-
lag reference compensation. Neither native gains nor acceptance limits changed.
Exact-static-command replay still rejected Clip05; one Clip06 transfer completed
but failed contact retention and penetration checks. A half-speed Clip06 replay
also failed; it is not a training input.

Dense grasp-frame checks exposed real reach compromises that had survived soft
fit convergence: Clip05 missed acquisition by several centimeters, and Clip06
by roughly 1.4cm. Arm/waist-only diagnostics precede supported root-height
corrections with fixed foot targets. The new corrections retain the independent
object track. Clip05 now reaches within about 1mm but has a hip obstruction;
Clip06 reaches the loaded grasp accurately but has a shoulder obstruction.
Continuous approach restoration avoids a contact-boundary discontinuity.
Paired original/source-camera/alternate-camera comparisons are retained in
pickup_bounds05/06_continuous_arrival_review_20261230 and copied locally.

The loaded-grasp clearance pass previously demanded separation of its own fixed
measured contacts. It now identifies those invariant constraints explicitly,
retains them in independent audits, and spends its IK updates on editable body
collisions. Existing task/contact/penetration gates remain unchanged. This is
a reconstruction optimizer repair, not a claim that either box now passes.


## Loaded grip, release and support corrections (continuation)

The goal remains incomplete: clips01?04 have individual measured witnesses;
clips05/06 remain unqualified and no tracker training has launched. The native
body is externally prescribed throughout these manipulation checks. A passing
trial is not a free-body balance or trained-policy robustness certificate.

Two real export defects were corrected with evidence preserved: physical finger
restoration now retains the complete new opening curve instead of jumping back
to an old grip at release; retiming now registers the closed posture offset
without inadvertently applying the opening easing twice. Static motor targets
are compared at float32-scale tolerance; physical task and collision limits are
unchanged. An explicit loaded-offset schedule separates unloaded acquisition,
lift-off and supported release. It does not replace native validation.

Clip05's new source grip passed a six-dimensional isolated disturbance screen
(after a small, separately reported equilibrium registration). The acquisition
was fitted with supported body motion after the documented arm/waist reach
failure. Reversing the verified insertion offset during opening and minimally
clearing the dense source withdrawal reduced planned release intersections.
The final kinematic candidate had about0.26mm unwanted depth and2.57mm intended
hand/object depth. Nevertheless its full native replay failed: some trials
lifted the crate, but measured finger deflection and deep contacts increased
through transport and the object was lost. These are negative results, not
training inputs. The raw traces, paired views and all parentage are retained in
pickup_robust_grip05_reverse_*_20261230.

Clip06's first transferred isolated fixture was placed at its recipient floor
acquisition frame. Its global fall-catch floor therefore interfered with the
intended unsupported disturbance test. Only that diagnostic pair is now raised
clear of the floor; the task reference is unchanged by fixture placement.
The screen checks initial floor clearance, including analytic cylinder/capsule
support heights. The corrected elevated test found a grip with100% retained
samples, maximum sampled hand/object depth2.41mm and self depth0.85mm.
This is an isolated grip hypothesis only; fresh complete fitting is in progress.
The earlier unraised tests remain marked unqualified and are not reused as load
certificates. The Clip05 donor fixture was independently checked and already
had roughly0.45?0.49m of actual floor clearance during the disturbance.

A synchronized Clip06 source-video review found the crate on the tabletop near
6.9s while its independent track still had about20.5mm of support gap. The
separate object-support calibration preserves scene, horizontal track,
orientation, time and robot; a smooth normal correction overframes199?208 is
at most29.3mm, then the reconstructed bottom stays0.3mm above the fixed table.
The support footprint is checked. Parent/candidate original/source/alternate
three-time comparisons are local in pickup_object_support06_review_20261230.
The old object-bound targets were retired; new grasp targets are regenerated
against this versioned independent track. No failed simulator object trace was
adopted as a reference, and no native mass, gains, geometry or acceptance limits
were changed.

The general procedure is maintained in the root GRASP_EXTRACTION_REFINEMENT.md;
this dated journal and out/demo_vid/residual_tracker6_20261227 hold capture-specific
results. The training launcher still requires all six exact checked references,
complete native traces, mechanical audits and visual evidence before allocating
training resources. No all-six qualification bundle exists yet.


## Complete crate-task trials; mechanical qualification still pending

Both crate motions now have complete task-screen trials, but neither is approved
for training. Clip05's baked60% contact-preload reference, replayed without any
additional load increment (loaded-preload probe case0), had98.1% required-hand
contact,93.2% unsupported carry,100% near-reference carry and1.38cm stable final
placement error. Its audit rejected21.7mm middle-finger/object overlap and7.23mm
unwanted overlap. Added load-stage compensation did not improve this baseline.

Clip06's late-preload trial (timing probe case4) had98.6% required-hand contact,
98.4% unsupported carry,100% near-reference carry,0.79cm mean carry error and
4.76cm stable final placement error. Its audit rejected6.79mm hand/object depth;
unwanted depth was0.913mm. Most severe contacts were at the released wrist, but
a later complete scenario scan also identified a smaller loaded index contact.
The object briefly oscillated about12cm during supported release before settling;
that transient was retained in the evidence and not substituted into its reference.

The first direct Cartesian release correction was rejected: it produced a15.9cm
IK residual,2.85rad arm changes and new collisions. Its immutable negative outputs
remain in pickup_robust_grip06_measured_release_20261230. The replacement reuses
bounded pose-preserving windows on physical states, freezes all finger commands,
root and legs, limits arms to0.18rad and waist to0.04rad, and preserves every
acquisition/carry pose. Its largest change was0.12rad. It is a hypothesis awaiting
fresh native verification, not an accepted replacement. Post-acquisition digit
opening probes now test the audited middle/index intersections through the
unchanged six-axis hand interface. No acceptance threshold was relaxed.

The physical screen now records native object masses and checks them against the
manifest: the four bottle objects are0.7kg and the two crates are2kg. These checks
passed. The native hand USD explicitly uses convexHull colliders for the sampled
wrist and middle-finger meshes. No mass, native gains, collision approximations,
policy inputs, rewards or architecture was changed. Four earlier individual
witnesses remain preserved, no all-six qualification bundle exists, and no new
tracker training has begun.

## Contact-attributed continuation (20:43 UTC)

The measured-incumbent preshape screen retained both crates throughout the
unsupported disturbance test. Clip05's sampled hand/object depth was0.826mm,
self depth0.655mm and maximum object drop1.71mm. Clip06's corresponding values
were1.428mm,0.842mm and2.05mm. These isolated results do not approve their
task-body fixture poses or full trajectories. Earlier unanchored template
searches found no retained crates; the positive controls exposed that loss of
the known grip rather than establishing an impossible task.

The signed left-index sweep on Clip06 preserved the late-static preload and
unchanged source control at slot4. All eight full-task trials failed the endpoint;
none is promoted. The frozen source case4 remains an individual full-task trial,
not a repeatability claim. No physics constants or pass thresholds changed.

New bounded contact-window workers for both crates include correlated measured
body/root errors as well as fingers/object, with an exact parent-state parity
check before optimization. The loaded wrist may move within0.18rad arm and0.04rad
waist joint bounds; root/legs and all fourteen motor targets remain fixed.
Measured load-bearing pad proximity is retained. Both workers are still
unqualified. Raw-state finite-difference checks of the worst Clip05 middle-finger
contacts agree with analytic arm distance derivatives to roughly0.0002–0.0006
meters per radian (float32 state perturbations); no reversed normal was found.

The complete Clip05 task-pass trace was visually inspected in synchronized
source/source-camera/alternate views through acquisition, standing lift and
table placement. It preserves the task but is still rejected for21.7mm overlap.
Its paired videos and quantitative audit are indexed in the one local dashboard.
Four earlier individual witnesses remain preserved. No new training is running.

## Continuation through 21:30 UTC: useful task trials, no new qualification

The complete bounded body-only workers finished their repairable geometry
scopes for both crates. Immutable planning/finger contacts remained. Native
snapshots, including variants preserving acquisition through8cm of measured
lift, lost the objects; none was adopted.

A32-proposal post-lift load-sharing bank kept the original body/motor path and
changed only bounded six-axis finger actions. Clip05 cases29 and15 passed the
task screen but retained16.49mm/20.54mm hand/object depth, respectively. Case29
had1.784mm unwanted depth; case15 had0.788mm. Clip06 case23 passed task criteria
with1.94cm final error but22.17mm hand/object and1.136mm unwanted depth. All were
rejected mechanically. Their paired source/source-camera/alternate renders and
three-time/contact/release sheets are local and indexed.

Offline object-feedback arm synthesis was tested separately at bounded gains
and existing finger actions. The best Clip05 raw outcome was close to its path,
but the complete audit failed task/mechanics with21.41mm hand/object and6.12mm
unwanted depth. No Clip06 feedback trial completed the task. No synthesized
body trajectory was promoted. The freezing tool exists, but a feedback-assisted
trial cannot pass the training gate.

A Clip06 release-only body repair with a fine left-index bank produced one near
task trial (case13), but its full audit failed: unsupported fraction0.8944 and
23.99mm hand/object depth. A Clip05 hand-and-arm disengagement optimizer preserves
the prefix through a measured stable load-transfer event at10.6s. Its maximum
earlier contact remains16.39mm near10.12s, outside that scope. A clear suffix
therefore cannot qualify the full motion. This limitation is explicit.

Native contact-separation instrumentation and explicit pre-step articulation FK
flushing are now being checked. The first instrumented jobs stopped after one
step because the telemetry reused the acquisition timing variable; the indices
were renamed and the jobs relaunched as native_v2. Their failed receipts and
all parent references remain intact. Four earlier individual witnesses are
preserved; all-six qualification and new tracker training remain incomplete.


## Later contact diagnostics: no new crate qualification

Four zero-residual bottle witnesses remain accepted individually. Crate task
trials still fail the dense mechanical audit. No all-six bundle or tracker
training exists. The user approved physical finger poses as the hand reward
reference, retaining hand/object weights 1/2 and the existing motor observation,
action and drive law. Commit 3b6322da implements this; two focused tests passed.

The bounded loaded-wrist projection retained the source task in both selected
crate trials but failed: Clip05 case0 had 18.87mm hand/object and 2.05mm unwanted
depth; Clip06 case31 had 10.69mm and 0.941mm, respectively. Their actual native
traces, parent/candidate three-panel videos, contact/release sheets and authored
visual assessments are local under pickup_loaded_wrist{05,06}_actual_review_20261230.

Isolated tests considered opposed thumb/rim contacts, frictional contact-wrench
allocation, deeper single-finger hooks, palm support and external side clamps.
None qualified a full motion. Static force balance and a clear initial pose did
not reliably predict dynamic retention. Broad palm insertion is obstructed by
real lattice posts: roughly 26mm slots cannot accommodate the roughly 88mm palm.
The posts are side-wall lattice elements, not just corner posts. Native finger
limits, masses, gains, friction and object geometry were preserved.

A diagnostic comparison of production settings against 32/8 solver iterations
at 5ms and 2ms steps did not rescue the selected exact grip. All repetitions
lost the object. This does not establish convergence for all motions and does
not justify changing production physics. ContactSensor net/filtered force
channels contain normal forces only, not tangential friction; reports now say so.

An isolated wrist-registration defect was corrected: plans must now match wrist
targets within 100 micrometers and 1 milliradian. A bounded root translation is
considered only after arm-only fitting fails. Such fixture placements are
explicitly not grounded full-body references. Precisely registered external
side clamps still lost both crates, including a 0--2.4mm inward preload bank.

A fixed-root/locked-body diagnostic is now testing whether repeated body-state
resets prevent normal grasp forces from accumulating. This is a hypothesis,
not a confirmed cause. It changes only the isolated static fixture and is
explicitly barred from grip-seed registration and training qualification.
Production replay and training settings remain unchanged.


## Body-prescription comparison and fresh geometric grip fitting

Five isolated static protocol comparisons are locally archived under
out/demo_vid/residual_tracker6_20261227/body_constraint_diagnostic. Of seven new
clamp/preload proposals for each crate, five retained under fixed-root plus
body-joint constraints and three with free-root plus body-joint constraints.
None retained under original resets, fixed-root resets, or fixed-root ordinary
body PD without resets. These are proposal counts, not repeatability statistics.
Constraints were imperfect. All remain nonqualifying isolated diagnostics.

The constrained-body full-motion follow-up also failed all four selected
repetitions per crate. Selected Clip05 final error was65.7cm; Clip06 was71.9cm.
No protocol change was adopted. Dense audits and paired native three-panel,
three-time/contact/release renders are local and indexed under
pickup_full_constraint{05,06}_review_v2_20261230. Orange bounds distinguish the
actual dropped object from the cyan independent reference. The earlier GPU0
render wrappers reported no_reservation and launched no worker; successful
replacements used free GPU1 and released its context. Other researchers' GPU
processes were untouched.

The next fit uses geometry-only initializations with explicit false qualification,
not a constrained-body donor certificate. Generic grip_initialization.py binds
one preshape/command proposal and required contacts by checksum. Existing grasp
targets, windowed fitting and motor-reference export accept that attributed
hypothesis. The original full-motion gate remains mandatory. Source video time
maps are respected for retimed parent clips; old equal-frame assumptions failed
clearly and their logs are preserved.

A geometry-reader bug was corrected: physical finger poses are used when present,
instead of compensated motor coordinates. A focused remote check passed physical
channel selection, legacy fallback and unchanged motor files. Tracker controls
and physics were unchanged. Target exports now include an explicitly unpromoted
seed state and focus clip. Fresh Clip05/06 windowed fits are running from
pickup_geometric_clamp{05,06}_targets_v3_20261230. No fresh native qualification
has run for these new motions, and training has not started.

## Contact-aware continuation and reduced-load pinch

The subsequent geometric side-clamp native trial for Clip06 failed: about2cm
maximum lift against71.7cm reference lift and72.0cm final error. Its nominal
240Hz kinematic clearance did not establish grasp acquisition. Paired native
and kinematic reviews and authored sampled visual assessments are local under
pickup_geometric_clamp_fit_review_20261230 and
pickup_geometric_clamp06_actual_review_20261230. Neither was promoted.

The first observed Clip05 rim pinch was also an unqualified seed. A complete
arm/waist fit plateaued near24.42mm at subframes and was rejected. Its paired
review is being rendered under pickup_observed_pinch05_fit_review_20261230.
An upward/diagonal insertion search and explicitly attributed stationary ending
extension support aperture/release proposals without changing the scene/object.
Size/patch transfer of this pinch to Clip06, including eight motor-search rounds,
did not yield a retained clear grip. These failed references remain preserved.

A reduced-preload Clip05 isolated proposal, template4 / env28 in
pickup_observed_pinch_forcecap_fixture_native_20261230, retained throughout the
screen with required-hand contact fraction1.0,1.705mm maximum drop,0.858mm
sampled loaded hand depth and no sampled hand self penetration. This is a static
grip hypothesis only; the fixture's lower-body/room pose is invalid and is never
inherited as grounded motion. Fresh full-body fitting starts from attributed
grip data under pickup_light_pinch05_initialization_20261230 and
pickup_light_pinch05_targets_20261230. All-six pickup qualification is incomplete.

Historical Clip06 late-preload trials had no explicit articulation-FK-flush
receipt. Their commands were materialized and replayed under the current
synchronized protocol; all eight repeats failed complete transfer. Historical
success/clearance does not transfer to this new replay. Current work instead
uses the explicitly synchronized support-orientation trial, with contact-depth
penalties added to complete-replay proposal ranking. The independent native/
dense/visual gate is unchanged. Revision327f992b passed four focused checks in
the approved Bluesclues dreamcontrol_62 environment. No tracker training began.

## Clearance paths and synchronized native replay

The new coupled wrist/finger acquisition paths for both crates were direct,
densely checked two-node paths. The generic bounded RRT fallback was exercised
in a synthetic obstacle test; it was not needed by these two acquisition paths.
No actual obstacle detour should be inferred from the presence of that planner.

Clip06's completed arm fit had zero sampled 240 Hz penetration before motor
compilation. The compiled, slowed candidate had about 0.701 mm nominal hand
penetration, so the pre-compilation audit cannot be inherited. Its full native
32-repeat trial completed with no qualifying repetition. The selected case9
lifted 0.71755 m, retained required-hand contact over 99.14% of the carry, and
finished supported with 5.269 cm position error. Its actual hand penetration was
10.513 mm (SDK maximum 10.88 mm), disqualifying it. Paired actual-state review:
pickup_path06_actual_review_20261230. Sampled visual review preserves the gross
floor-to-table task; it does not override the failed physical gate.

This near-miss is eligible only as an attributed local correction input. The
loaded-contact optimizer is bounded to three window passes before measuring
fresh native dynamics. Source references and the final qualification thresholds
are unchanged. A separate bounded 14-motor-command refinement bank is prepared
from an attributed isolated native grip; it likewise requires full native
replay, materialization of any selected commands, and a new zero-control replay.

Clip05's completed supported-body fit reduced its peak penetration to 7.120 mm,
but did not pass. A local arm/finger polish is running with the supported root
and legs retained. The older supported v3 candidate also has an excessive
backward lean at the ending and remains rejected, irrespective of its grasp.

Strictly fixed-wrist, finger-only endpoint projections failed for both crates.
The subsequent identity-grip proposal preserves the recorded absolute native
motor values exactly and allows at most 2 mm / 0.01 radian wrist correction.
Clip05 remained infeasible within these bounds; no packet was exported.
Clip06 produced a geometrically screened packet and is undergoing a fresh
isolated native-load comparison against an unchanged positive control. Neither
donor retention nor a clear physical target constitutes full-motion approval.

Four bottle motions retain their individual qualified two-second terminal-hold
witnesses. Both crate motions are still unqualified. No tracker pilot or
training has been launched. The user's physical-finger reward-target approval
is implemented separately; hand/object reward weights remain 1 and 2 and the
motor commands, observations and policy action law are unchanged.

## Subsequent native checks and bounded contact prediction

The local Clip05 support polish reached zero nominal penetration at240Hz and
about0.147mm foot drift. Its exact lineage was assembled against the preceding
supported-body candidate, with independently checked5mm per-axis root bounds
and0.12radian leg bounds. Motor compilation/retiming reintroduced1.181mm nominal
hand depth, which was explicitly recorded rather than inheriting the zero
pre-compilation result. All32 native repetitions failed acquisition. The paired
actual-state comparison is local under pickup_path05_actual_review_20261230;
the measured orange crate stays on the floor while the cyan reference rises.
Its late arm return is also visually poor. No motion was promoted.

The Clip06 identity proposal retained5/7 new static repetitions. Its newly fitted
trajectory was nominally clear before compilation and0.569mm afterward. Of32
zero-control full replays,4 finished within8cm after a full-height lift, but none
qualified mechanically. Selectedcase5 completed the task-motion screen:71.623cm
lift,99.893% required-hand carry contact,0.832cm mean /2.078cm maximum carry error,
3.999cm final error,98.182% actual unsupported carry, stable supported finish.
Its unwanted depth was0.895mm; hand depth was11.772mm geometrically /12.635mm in
SDK contacts. Paired review is pickup_identity06_actual_review_20261230.

A prior three-pass finger-and-arm correction lost retention in its fresh native
replay. Current arm-only repairs therefore preserve all motor commands and the
observed acquired prefix. One comparison retains the original positive-clearance
prediction; a second uses1.5mm force-bearing hand/object deflection in the
measured scenario only, with positive nominal clearance and unchanged final
qualification limits. Deepest contacts arise around placement/withdrawal;
earlier carry SDK depths are roughly3–4mm. Fresh dynamics are mandatory after
each bounded three-pass prediction.

The Clip05 identity projection remained infeasible under both2mm/0.01rad and
5mm/0.05rad wrist bounds. Its saved checkpoint localized the remaining overlap
to the left middle finger. A new unqualified two-hand proposal permits an
attributed pad subset instead of requiring every observed pad to stay near the
rail. Every collider must remain clear and actual bilateral retention/full
pickup are still required. This proposal is running; it has no retained-grasp
or full-motion certificate. No tracker training or pilot has started.
