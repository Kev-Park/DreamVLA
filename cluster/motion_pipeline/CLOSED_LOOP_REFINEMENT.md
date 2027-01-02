# Refining a demonstrated pickup for a free humanoid tracker

Start with a registered scene, the source movie, a camera and source clock,
and an articulated motion with a verified physical pickup. This is a second
test with a freely balancing robot. Keep the original body, desired physical
finger angles, compensated motor targets and object motion as separate
channels. Retain their original files and hashes.

## What to measure

1. **Route and timing.** For each comparison export two synchronized movies,
   parent and candidate. Each shows the source frame, the reconstruction from
   the source camera and an oblique view. Use the original map from motion time
   to video time. Compare approach, first sustained contact and loaded motion.
   Scrub around each clearance minimum, abrupt change or loss of contact.
   Inspect the moving object, legs and inactive arm in both views. Watch for
   a change of side, a shortcut through a support or a reach that ends at a
   different part of the object. Check surrounding frames even on a full pass.
2. **Physical transfer.** Record the first episode in every slot, including
   failed grasps and the last physics substep before automatic reset. Log
   contact forces, actual link transforms, free object states, controls, policy
   revision, termination cause and time. Confirm gravity, no attached object,
   no pose writes after initialization and the intended mass and materials.
3. **Geometry coverage.** Compare the simulator collision manifest to the
   detailed link model. A link can move in the simulator without having a
   collider. Register the detailed geometry to the recorded links, verify
   forward kinematics against their measured positions, and replay **every**
   physics substep. Check self contact, the room, the object, active digits
   and non-grasping fingers. Report peak depth, the offending pair, time and
   exposure. State which contacts the audit excludes. A replay can veto a
   collision. It cannot add a missing force to a previous rollout.
4. **Continuity and visual fit.** Review peak joint speed and limit excess,
   acceleration and jerk at a common sample rate. Measure loaded foot motion
   separately from stepping. Project the executed wrist and elbow through the
   calibrated camera at the same original video instants. A human wrist is a
   useful warning for gross deviations. It cannot certify a robot grip.
   Examine finger orientation and separation from the supporting surface even
   when the wrist is high. A short geometric gap alone does not prove sliding.

## Pick the first failure to repair

| Observation | Local intervention | Regression check |
|---|---|---|
| An elbow blocks an otherwise plausible reach | Enumerate arm configurations for the same wrist frame. Check FK, limits and swept clearance, then fit a smooth connection to the parent. | Reject branch jumps or a route on the wrong side of the obstacle. |
| The arm clears a table in the planner but skims it in execution | Measure distal finger leverage, link-to-table distance and the projected hand path. Lift or rotate the free hand and blend out the change before closure. | Check both the minimum gap and time near the surface. Keep the approach side and aperture. |
| The body shifts in response to an arm edit | Measure shoulder drift separately from wrist error relative to the moving shoulder. Probe world-frame and arm-local corrections separately. | Recheck stance, hip, idle arm and the opposing hand. A seemingly local command can change whole-body balance. |
| The hand arrives at the right place but misses the grasp | Reconstruct object-local contact patches, opposing normals, digit load and the timing of finger closure. Test arm and motor changes separately and in combination. | Check that both required hands bear load and the initial support unloads. Measure premature displacement and tipping. |
| A loaded object tilts, drops or passes through the body | Use the measured in-hand offset and surfaces to estimate a corrective arm displacement. Preserve the relative hand span for a bilateral grip. | Check the payload against both knees throughout the carry. A predicted rigid transform is never imposed on the object. |
| The object arrives but is moving at timeout | Ease the controller's body cue toward a demonstrated final posture after lift. Retain the demonstration, episode clock and evaluation targets. | Audit the true cue, including lookahead. Measure drift and velocities in the original final window without extra time. |

Protect the previous successes. Keep an unmodified control, a replay of the
best existing command and the parent of the current change. Use a small set of
smooth perturbations, group all repeats of a command, and reserve fresh
rollouts for confirmation. Never select an individual good frame or simulator
slot as the training trajectory. If the arm cannot resolve a conflict, record
the failed arm attempts before changing the stance. Preserve world targets and
foot support and record all changes to the initial root.

## How this implementation works

* [SSIK](https://personalrobotics.cs.washington.edu/ssik/) supplies alternate
  seven-axis IK solutions in `ssik_arms.py` and `collision_routes.py`. Use the
  calibrated G1 chain and verify candidates with a separate FK calculation.
  The sampled joint-lock solver does not certify that an empty sample means
  unreachable. Keep the numerical parent as a competing proposal.
* [Keep In Touch](https://arxiv.org/abs/2612.37691) motivates the surface and
  load records in `kit_load_check.py`, `grip_clock.py` and `grip_events.py`.
  The sampled force balance uses aggregate link contacts, assumed friction
  and limited effort. Its feasible and infeasible counts are diagnostics.
  Native dynamics, opposing digit loads and actual transport decide a pickup.
* [ATLAS](https://arxiv.org/abs/2611.39194) motivates separating the
  demonstration from the commands in `contact_command.py`. Each intervention
  passes through the same controller. An offset to the encoder input or the
  motor reference stays out of the physical target and evaluation clock.
* [SIMON](https://arxiv.org/abs/2612.35514) motivates using execution feedback
  to choose the next change. `execution_probes.py`, `execution_refinement.py`
  and `clearance_search.py` use measured poses, contact normals, camera
  evidence and local Jacobians. These are project-specific adaptations of
  the ideas in the three papers. Only SSIK runs as an upstream solver.

`clearance_design.py` groups trials by command and fits a regularized local
response from whole groups. Its ranking prioritizes the first failed part of
the pickup. It explores a few nearby combinations and repeats the leader.
The ranking is only for choosing proposals. It never changes the learner,
the simulator, the scoring thresholds or the acceptance test. If the proposal
search has been calibrated on the test motions, describe the results as
repeatability on those motions. Require new demonstrations before claiming
transfer.

## Replaying an experiment

These modules run from the repository root in the approved simulator
environment. A run needs the original data, controller dependencies and
checkpoint supplied separately. Use a fresh output directory for each stage.
The reference implementation expects six motions and a G1 with two
DreamControl hands. The same decisions apply to new tasks after adapting the
contact roles, support geometry, loader and completion criteria.

```bash
P=cluster.motion_pipeline
python -m "$P.ssik_arms" "$REFERENCE_DIR" "$IK_AUDIT"
python -m "$P.kit_load_check" "$BUNDLE" "$CONTACTS"
python -m "$P.tracker_job" evaluate "$JOB" --assets "$BUNDLE" \
  --run-dir "$TRAINED_RUN" --sonic "$SONIC" --gpu "$GPU" --contact-study "$STUDY"
python -m "$P.contact_score" "$JOB/results" "$JOB/audit" --contacts "$CONTACTS"
python -m "$P.grip_events" "$CONTACTS" "$BUNDLE" "$JOB" --output "$EVENTS"
python -m "$P.validate_command_trace" "$JOB" "$COMMAND_PROOF"
python -m "$P.method_screen" "$AUDIT" "$JOB" --workers "$WORKERS"
```

The study file specifies the checkpoint labels, copies per clip and an optional
hashed command bank. Omit the command trace step for a study without a bank.
A command bank contains per-clip arrays of body offsets, finger drive offsets,
joint names, variant assignment and supporting evidence. Derive it from a
complete prior run, and verify its manifest and data hashes before reusing it.

`clearance_search` consumes three prior groups via repeated `--history` pairs
of job directory and `events.json`. These are the measured refinement,
the exterior route probe and the camera probe, all with the same incumbent.
For a subsequent round, pass each calibrated run to `clearance_design` with
`--history JOB EVENTS_JSON SCREEN_JSON TRACE_JSON`. Give the resulting JSON
to `clearance_search --design` alongside the same three prior groups.
Freeze commands before the following randomized crossover.

```bash
python -m "$P.balanced_commands" "$BANK" "$PLAN" --seed "$SEED" --choices control incumbent replay trial03
# Evaluate each period's study.json as above. Supply jobs in plan order.
python -m "$P.paired_physics_audit" "$PLAN/plan.json" "$AUDIT_ALL" "$JOB1" "$JOB2" "$JOB3" "$JOB4" --workers "$WORKERS"
python -m "$P.contact_review" "$VIDEO_PLAN" "$TRACES"
python -m "$P.tracker_job" render "$RENDER" --assets "$BUNDLE" --evaluation-dir "$TRACES" --gpu "$GPU"
```

The example labels refer to a particular search. Use the frozen bank's labels
for a new comparison. Each condition occurs once in each physical slot and
equally often per launch. A slot is a matching key. It is not an independent
demonstration. In the review plan map each panel label to a job directory,
checkpoint label and per-clip variant. Enable `match_slot` for two conditions
with a shared slot. Label deliberately selected examples and report group
counts alongside them.

## When a clear arm path still fails in closed loop

Use the earliest measured error to choose a correction. A visually accurate
wrist path can coexist with an unintended step or a dragging fingertip.

* Check the whole approach against every room proxy, including edge strips,
  rails and legs. `method_screen` reports proximity and link-origin travel at
  the control rate. `surface_travel` instead checks every physics sample from
  reset to the demonstrated closure. For each interval it follows one point
  fixed in the digit's coordinates relative to the same obstacle and measures
  displacement in the starting tangent plane. It counts motion only when
  that pair stays inside the band at both ends. Inspect overlap, distance
  under 2 mm and distance under 15 mm separately. These geometric estimates
  do not measure friction or the normal load on the table.
* If a digit approaches a surface too closely, use the local surface normal
  and distal-point Jacobian. Test both clearance along the normal and a
  vertical detour. Blend the displacement out before the grasp. For a carry
  error, estimate the discrepancy between the free payload and the recorded
  path only while all intended hands support it. `free_execution_ik` fits
  a smooth local correction to these observations. It leaves failed drops in
  the score and excludes detached flight from the fitting target.
* Check whether the desired payload path intersects the **executed** body.
  `support_envelope` reports deviations of both ankles and the pelvis. It
  also recomputes clearance after a hypothetical horizontal registration of
  the base. Use that counterfactual only to diagnose where to intervene.
  The simulation never receives the corrected base transform.
* When a balance shift explains the obstruction, `pregrasp_balance` tries
  short lower-body cues computed from the two ankle targets. Measure the
  resulting foot motion. A quieter base may leave the wrist short by the
  full distance of the prevented step. `refit_balance` ranks stances across
  all complete repeats and solves again for object-relative palm and digit
  markers at the measured posture. Keep the independent stance and original
  reach as controls. Reject variants that rely on a new step, a change in
  approach side or unsupported object motion.

```bash
python -m "$P.surface_travel" "$SWEEP" "$JOB" --workers "$WORKERS"
python -m "$P.support_envelope" "$CONTACTS" "$FEET" "$JOB" --variants $CONDITIONS --workers "$WORKERS"
python -m "$P.freeze_commands" "$FROZEN" --seed "$SEED" --history "$JOB" "$EVENTS/events.json" "$AUDIT/screen.json" "$COMMAND_PROOF/trace.json"
```

For a multi-run selection supply one history tuple per calibration job.
Check the resulting source labels and command hashes. If two conditions for
a clip have identical command hashes, they are repeated measurements of the
same intervention. Keep their labels and avoid counting them as different
methods. Freeze the selection and allocation before the next evaluation.

For a rapid visual diagnosis, set `stills` to true on **both** entries in
the paired review plan. This writes synchronized three-panel sheets for
approach, closure, carry and overview, plus release when available. Check
the saved source and motion times, count of distinct frames and common end
time. An early termination can truncate a review and repeat its last frame.
Render the full movies for shortlisted changes before adopting a trajectory.

## From a repeatable miss to a tested command

Use the synchronized video and the first measured miss to choose an
intervention. Keep the recorded hand and object trajectories as fixed
scoring targets. A correction changes the cue provided to the existing
tracker. It is conditional on that controller and its timing.

* **The elbow is too high or crosses the body.** In `ssik_sequence`, sample
  the measured free reach at 0.2 s intervals. For each sample, compute the
  null space of the wrist Jacobian. Lock its strongest joint at several nearby
  angles and compare SSIK with a local numerical solve on the same locks.
  Test FK, joint bounds and detailed geometry before connecting the options
  in time. A dynamic program trades projected elbow error against abrupt
  changes of joint corrections. Recheck the interpolated curve at the
  reference frame rate. Fade it out before the first observed touch. Only
  the subsequent free rollout determines whether balance and grip survived.
* **Hand or payload misses its route.** `execution_repair` derives a parent
  from the distribution of prior rollouts. With a stable grip, fit the
  remaining payload displacement using the measured arm Jacobian. Compare
  a mid-carry correction with a full correction and a change in the final
  body hold. A path error can change sign during a lift. Averaging it into
  one translation can hide the error.
* **The obstruction or contact comes first.** For a deeply obstructed reach
  try paths forward and laterally around the body in its measured frame.
  For acquisition errors measure the distal pads relative to the object
  before lift, distinguish hand span from common translation and test the
  finger drive separately. Do not follow a falling payload with a moving
  target. A short lift or a quiet ending after a drop cannot qualify.

Run these tools on calibration trials only. The following examples expect a
completed calibration job, its event and command records and a dense screen.
The SSIK comparison uses the exact parents identified during repair. It
requires the tested SSIK 9.4.1 package and the registered G1 axes.

```bash
python -m "$P.execution_repair" "$BUNDLE" "$CONTACTS" "$REPAIRS" --history "$CAL" "$EVENTS/events.json" --screen "$AUDIT/screen.json" --trace "$COMMAND_PROOF/trace.json" --seed "$SEED"
python -m "$P.ssik_sequence" "$BUNDLE" "$CONTACTS" "$ELBOW" --parents "$REPAIRS/bank.json" --history "$CAL" "$EVENTS/events.json" --seed "$SEED"
# Run and audit the repair bank as a new calibration job first.
python -m "$P.qualify_commands" "$TEST" "$TEST_EVENTS/events.json" "$TEST_AUDIT/screen.json" "$TEST_PROOF/trace.json" "$FROZEN" --seed "$SEED"
```

The last step ranks distinct candidates by repeated pickup and clearance
first. It uses task, route, rest, camera and smoothness statistics to break
ties. Eligibility requires a full pickup on every calibration repeat and
over 2 mm of sampled room clearance on approach. This is a filter for
selecting a command to study, separate from the unchanged pickup metric.
The plan under `balanced/` contains the original, the parent and two
challengers. On a hard clip the highest-ranked challenger can still be
ineligible. Keep that label in the measurements. Never silently promote
the best failure.

Use all allocated slots to compare the frozen commands. Inspect both
views at earlier clearance minima, look for lost grasp or a change of
approach side, and run the full-rate surface check. Where only a subset of
scenes improves, keep a per-scene decision with the command digest and
leave the other references unchanged. An outcome conditional on one
checkpoint and six videos is insufficient evidence for a new training
default on unseen scenes.

### When individual joints run out of travel

Compare object-local hand span just before closure to the measured physical
grasp. If the shoulder is already at its allowed adjustment limit, solving a
free joint increment and clipping afterward can discard most of the useful
correction. `bounded_refinement` places the absolute joint and command
bounds inside a sequence solve. It maps each measured state back through
the command clock, including held positions. The two arms share a residual
on their relative wrist and pad positions. For a hand that is free, use
nearby obstacle surfaces and the full approach, including idle fingers.

Use the selection receipt from the previous step. The solver reads every
repeat of the identified command and enforces a soft, one-sided preference
for clearance using the measured normals. A local linear model can predict
motion of a held object only while the hands carry it. Rotations, balance
and contact can all change after applying the cue. Repeat the same physics,
continuity, camera and visual checks after running it. Inspect the recorded
iteration limit, improvement and remaining actuator travel for each proposal.

```bash
python -m "$P.bounded_refinement" "$BUNDLE" "$CONTACTS" "$BOUNDED" --history "$TEST" "$TEST_EVENTS/events.json" --screen "$TEST_AUDIT/screen.json" --selection "$FROZEN/selection.json" --seed "$SEED"
```

### When the object and body need the same space

Measure the displacement of the pelvis while the payload should be rising.
Keep all repeats. If the arm is clear when the wrist is fitted offline but
hits the hip in execution, compare a small support change by itself with a
change that compensates at the wrist. `loaded_support` takes the direction
from the median measured drift. The planned translation is a virtual target
for joint IK. The simulation starts at the original pose, and there is no
root or object position command. If a previous foot placement cue exists,
recover and check it first. Scale only the additional cue back to feasibility.
Replay the two ankles through independent forward kinematics. Compare the
feet and camera track from the resulting free rollout, including failed picks.

For an idle hand constrained between a support and the thigh, use the
room contact normal and the opposite shoulder as two directions. Try small
smooth detours in both directions together. Score both room and self
contacts. Correcting the room alone can push a thumb into the hip.

For a two-handed load compare changes in opposing pad span with changes
in curl at the fingers that bear the load. Preserve a free approach and
the intended release. For a clear single-hand pickup compare the final
body hold with measured position corrections. These hypotheses come from
the previous screen. They are alternatives for calibration and none is
accepted by the generator.

```bash
# Use the audited bounded calibration job and its own qualification receipt.
python -m "$P.loaded_support" "$BUNDLE" "$CONTACTS" "$PROPOSALS" --history "$TEST" "$TEST_EVENTS/events.json" --screen "$TEST_AUDIT/screen.json" --selection "$FROZEN/selection.json" --seed "$SEED"
# After replay and scoring, inspect actual support and root motion.
python -m "$P.stance_transfer" "$STANCE" "$NEW_JOB" --workers "$WORKERS"
```

The support report compares the original ankle and pelvis tracks to the
physics samples, separately before lift, during loading and during the rise.
It checks ankle kinematics against the simulator link records and follows
the instantaneous low point on a sole sphere over each 5 ms interval.
Near-floor displacement is measured only while that sphere stays within
5 mm of the floor. Inspect the height and displacement together. An ankle
can move while stepping. Without measured ground reaction forces this
does not determine how much the loaded sole slipped.

### Make a smaller change after a whole-arm correction fails

`local_response` uses the same inputs as `loaded_support`. If an idle
finger touches the room, moving its whole arm can change the opposite grip.
Replay the exact troublesome state and project its separating normal onto
the idle digit joints. Test that local change with a smooth onset and
release. If instead the approach is already clear, reduce the earlier
correction toward the original route. Compare the calibrated camera and
the physical margin. During loaded motion, test relaxing saturated arm
cues separately from bringing the shoulder forward. For two-handed
grasps compare the expected and executed duty of individual load pads.
Check for a tilted or tossed object even on large measured rises.

### Confirm and retain a correction for a particular recording

Choose the clip and calibrated label explicitly before the next free runs.
`confirm_commands freeze` checks each selection receipt, including the
actual command digest. A clip must have passed on every calibration repeat
and cleared the approach screen. The tool never takes an ineligible
alternative because it was ranked first on a difficult scene.
It constructs four conditions, randomized over physical slots.

* Control uses the original commands.
* Body uses only the pose corrections and their optional final hold.
* Digits uses only the compensated motor correction.
* Paired uses the exact two components together.

For excluded clips every condition is deliberately identical to control.
Report them as unchanged. They contribute no evidence on the effect of a
correction. Report both the selected subset and the complete denominator.
Save the score, contact events, trace proof, full-rate replay, calibrated
camera screen and approach sweep for every selected slot. Compare paired
and original films at the same physical slot. Inspect a failure as well as a
pass whenever possible. Record limits of the evidence in the review note.

The local adoption rule for the combined command requires more full and
strict pickups than **each** component alone and control. At least half the
paired repeats must pass the strict check. This requires a sustained lift,
the full existing pickup test, zero measured unwanted depth from either
audit and zero measured joint-limit excess in the continuity record.
All paired approaches must have more than 2 mm of active hand clearance
from the room. Retaining a command additionally requires a linked visual
review. This selection rule leaves the trial score unchanged. It is a
repeatability criterion for further experiments, not a deployment test.
Do not infer that every attempt or a new scene will be collision free.

```bash
# Each --pick names a clip, a qualify_commands output folder and a label.
python -m "$P.confirm_commands" freeze "$FINAL" --seed "$SEED" --pick "$CLIP" "$FROZEN" first
# Evaluate the four balanced periods and run the audits before retention.
# The proof prefix is followed by _JOB/trace.json for each job.
python -m "$P.confirm_commands" adopt "$FINAL" "$ALL/all_slots.json" "$EVENTS/events.json" "$CAMERA/screen.json" "$SWEEP/sweep.json" "$PROOF_PREFIX" "$OUTPUT" --review "$CLIP" "$VIDEO" "$NOTE"
```

Put the jobs and audit directories under the same study directory. Use
the paired video plan with a shared physical slot. Repeat `--review` for
each retained clip. The resulting `study.json` is opt-in. It replays one
unchanged control and one selected command per clip, with two originals
for every excluded clip. Keep the hashed inputs with the archive. The
command files are not demonstrations or learned weights. They encode no
change to the training recipe or the default tracker.

## Distinguish an unintended step from an arm error

Use the ankles and pelvis in the measured free rollout, the desired body in
the same room coordinates and the native object path. `stance_transfer.py`
checks the detailed ankle poses against simulator observations. It compares
foot and pelvis offsets before, during and after takeoff. Travel of the
lowest material point near the floor can reveal a sliding foot but cannot
establish normal load. Record sustained loss of floor proximity separately.

If the plate or crate intersects a knee, check where that knee was before
the hands touched the object. If an unwanted step happened first, correct
the approach before tightening the grip. `borrow_cues.py` groups repeated
commands across earlier screens and compares a command that transfers
load with one that kept the feet near their intended locations. Recompute
leg IK for intermediate virtual pelvis trajectories, then verify each
ankle transform. Compare different amounts of arm correction as the object
comes under load. For a reach that already transports the object, vary
the arm path and the ease into the final body cue while leaving the physical
target clock fixed. Check the endpoint velocity, especially after a fast
arrival. Keep both parents as control conditions.

When arm-only attempts have demonstrably failed and placement adaptation
is authorized, `reach_placement.py` can test a small planar robot translation
opposing the measured drift. The shift is bounded by 10 cm in this diagnostic.
Every trial stores the attempted arm corrections and the planned translation.
The simulator places the entire articulated body once at reset with the
original height, orientation and velocity. Check both the robot and the
object against their time-zero poses before acting. The original camera,
room, target and commanded world path remain fixed. Never force a root
location during control. Report the resulting change in camera error,
foot motion, object transport and collisions. Keep shifted cases out of
unshifted command qualification, even when their automatic scores pass.

## Interpretation of the six-motion scores

* A sustained lift requires at least 200 ms continuously above 1 cm of rise
  with over 3 mm of support separation, upward environment force no greater
  than 10% of weight and digit load over 0.1 N on each required hand.
  This event can occur outside the intended carry interval.
* The timed task requires a complete episode, no geometric support for at
  least 90% of the target carry, required contacts for at least 80%, position
  within 5 cm for at least 80%, final error below 5 cm and the expected support
  or hold. During the final 0.4 seconds require peak linear speed below
  5 cm/s, angular speed below 0.25 rad/s and drift below 1 cm.
* Report the two flags separately. A timed task pass can have a brief
  interruption in load that precludes a continuous lift. Require both for a
  demonstrated pickup. Also require native and detailed geometric checks.
  The current tolerances are below 1 mm for unintended contacts and below
  3 mm at an active hand against the object. These allow simulation tolerances.
  They do not certify zero intersection.
* The detailed audit excludes ankle to room contacts and object to room
  contacts from robot penetration counts. Inspect support separately. Sample
  every physics step, state the step rate, and retain all failures. A successful
  example alone is insufficient to replace an approved trajectory.

## Separating a blocked route from grip and timing errors

First compare the parent and candidate at the same source times. Include
the first obstructed pose, a point just before contact and one after the
load transfers. Use the alternate camera for hidden surfaces. Check the
whole motion at the physics rate. A cue to the wrist may move a hip even
before the wrist starts moving because the controller previews the motion.
Keep a repeat with the original command and one with the current parent.

* **Arm or payload blocked.** In `response_basis`, estimate a bounded linear
  combination of earlier arm edits from measured changes in hands, ankles
  and pelvis. Use only matching input data and stance plans. Reject a fit
  that relies on a single unstable repeat. When the estimate mixes too many
  changes, transfer the approach of an idle hand or a carry segment alone.
  The `section` modes separate shoulder, elbow and wrist contributions.
  A fitted response is useful for choosing the next test. It is never a
  substitute for the subsequent simulation.
* **Local overlap.** `swept_correction` uses the actual contacting link and
  surface normal from multiple rollouts. A small, smooth joint displacement
  moves an idle fingertip in that direction. Check the opposite side of the
  hand against the body. For a payload, use samples with measured load in
  each required hand. Fit both wrists to the same displacement and penalize
  changes of span. Check the new grip, the release and the support surface.
  Do not route the body after an object it has already dropped.
* **Body in the way.** When the obstruction starts before closure, check
  where the hips and knees went. `support_turn` tests a virtual turn about
  the vertical, with either sign and several amounts of waist compensation.
  Solve for both ankle frames independently and taper the turn near joint
  limits. Record the full virtual translation and angle curves and verify
  them with native forward kinematics. Reject an infeasible turn. Keep the
  physical reset unchanged. The free simulation receives only ordinary
  joint commands. Measure slip and unintended steps with `stance_transfer`
  after the new commands run. Do not pass a rotated solution to a routine
  that assumes a translation-only ankle plan.
* **Unplanned step.** Compare the first observed ankle departure with
  the robot's projected mass center and measured sole extent. The
  `support_margin` check includes the mass of the articulated robot,
  omitting the object before pickup. It uses a smoothed forward velocity
  and a constant-height pendulum approximation to propose how far to sit
  back. Validate each ankle solve. An admissible reference pose does
  not guarantee a stable step in the free simulation. Report the two
  results separately.
  If arm-only attempts have failed and initial placement is authorized,
  `--initial` takes the earlier placement experiment containing that
  evidence. It moves the pelvis in the first pose and re-solves the legs
  around the original sole positions. Keep the original pelvis velocity
  and derive leg velocities from the first two refitted samples. Apply
  them only in the ordinary episode initialization. Verify the starting
  joints, root and free object against the new pose and old scene. The
  IK cue transitions into the original command. Treat this as a different
  initial condition. Never merge it into a command-only result.
  For a grasp sharing a corridor with an obstacle, `approach_translation`
  also tests small planar offsets along and across the approach. For
  single-hand floor grasps it moves the hip away from the carrying side.
  For a wide payload it uses the common displacement of the pelvis. Record
  translated trials with and without a compensating reach when applicable.
  Keep the feet on the same plane, audit the actual step in free playback
  and render frame zero from that slot's verified initial pose. A virtual
  root displacement used to solve ankle IK has a different meaning.
  A tracking policy may step *toward* a barrier when initialized farther
  away. Pass the first translation experiment to the same generator with
  `--previous JOB` to measure a signed response. Check that its unshifted
  parent has the same commands, settle clock and input hashes. Use offsets
  along and across the nearest support edge for elevated targets, or the
  approach heading for floor targets. Compare both signs with the same
  joint and motor arrays. Only the unshifted case qualifies for the
  command-only exporter. Inspect the approach and both feet at the new
  locations, including during the first balance correction.
* **The step shrank but the hand stopped short.** Compare the observed
  wrist frame and three distal finger links with a rollout that actually
  loaded the object. Use `reacquire` in `response_basis` with that trial
  as the donor. Subtract marker errors in the fixed scene, then use
  bounded Jacobian steps and a temporal spline to recover the grasp from
  the new posture. Give a two-hand grasp an additional relative-span
  check. Fade the donor away after acquisition and follow the original
  demonstrated carry. Recheck collisions at every simulation substep,
  including the approach and the turn away from the knees. A physical
  load is evidence for the local target, not for the donor's full path.
  If free balance moves the shoulders during this correction, use
  `measure_again` with the same donor and the return experiment as its
  history. Fit the responses of both feet, pelvis, wrists and digits from
  repeated perturbations with identical stance and drive. Penalize noisy
  directions and large steps. Compare this prediction with an optional
  local Jacobian update for the remaining error. Verify measured contact
  separately from marker error. A retained load can pass through the hip
  when the simulator lacks a collider there.
  Another option is `align` in `response_basis`. Pick a source with less
  foot displacement and a second command with at least two measured lifts.
  Supply `--registration JOB` to link the earlier arm-only failure records.
  Compare the digit centers in the two free executions over the same
  closure window. Test a fraction of their common horizontal displacement
  at reset with and without borrowing the loaded arm cues. Preserve the
  first leg solution. A large difference between the hands or a large
  vertical error cannot be corrected by translating on the floor.
  Compare all adjustments to the unshifted commands and retain the
  ordinary placement and approach checks.
  For two loaded grasps with matching lower-body commands and compatible
  preview clocks, `interpolate` instead blends the upper body and finger
  cues independently before and after lift. Run through the full tracker,
  because the quality of the output need not lie between the inputs.
* **Load or hold lost.** Check the measured digit patches, load duration,
  relative slip, final speed and drift separately. `grip_settling` varies
  finger pressure smoothly with the existing motor limits. `timing` in
  `response_basis` can instead vary the arm lead around contact or a lift.
  For a transport that reaches the target, vary the final body cue and
  time available to settle independently. Retain the original object
  trajectory, deadline, digit timing and physical scoring windows.
  If a carry settles reliably but its approach fails, `borrow_steady`
  transfers the loaded arm command alone to a parent with a clear approach.
  Compare the result with the same trials holding the digit motor targets
  constant near the end. Apply this only when a final hold is intended.
  For a carry ending in placement, `borrow_loaded_arm` retains the current
  leg plan and tapers the arm transfer out at release. Recheck both the
  approach and carry since the controller sees future frames.
  For a steady hold only, `counter_drift` estimates translation and rotation
  over the terminal interval from repeated loaded carries of the same
  command. Fit a small opposing arm motion at the recorded wrist posture.
  Use the unused tail of a paused preview clock to express it. Include a
  timing control and a reversed correction. Report the change in the
  sampled leg reference and retain the original episode horizon and tests.
  Never fit against an intended release, a fall or a single best trial.

Each generator reads a bundle, contact records, a fresh output path, a
seed and one or more `--history JOB EVENTS_FILE` pairs. For
`response_basis`, supply one `--pick CLIP JOB VARIANT REASON DETAIL` per
clip. The detail is a donor `JOB/VARIANT` for section transfer, reacquisition
or measured refitting, `auto` for a sweep or drift correction, or `settle`,
`rise` or `grip` for timing. For `support_turn`,
use `--pick CLIP JOB VARIANT SIDE`, where the side is the blocked hip or
knee. For `support_margin` omit SIDE. Use the same number of alternatives
per scene in a batch.
Evaluate and visualize each shortlisted solution with the procedure above.
Retain the hashes of all source commands and trials. Report a replay of
the exported command as an integration test, separate from the matched
comparison. Recheck the same commands on another checkpoint when available.
Differences there expose controller dependence even on the same video.

## Checking small placement errors and replaying an export

Use `confirm_commands stress` with one or three locked comparison folders
and the earlier placement job. It keeps a common initial translation per
simulator slot across periods. The selected motions start at the reference
or 3, 6 and 9 mm away in eight evenly spaced directions. The others are
unchanged controls. Use `validate_command_trace` and `method_screen` on
every period. Verify the measured initial positions, input arrays and
per-slot condition coverage before comparing these results. Use the test
to report sensitivity only. It is excluded from command selection.

An exported command package holds the arm and motor offsets, preview times
and the decision record. The scene, reference data and both checkpoints
are external. If the package changes location, create a new study file
that points to the verified local bank. Keep all the original files.

```bash
python -m cluster.motion_pipeline.confirm_commands rebind \
    "$EXPORT" "$BUNDLE" "$TRAINED_RUN" "$SONIC" "$NEW_STUDY"
```

Use `$NEW_STUDY` as the contact study for evaluation. The two slots per
clip verify that the commands load correctly. They do not replace a
balanced performance comparison.

## Distinguishing an unstable grip from an unstable stance

For a carried object that must remain in the hand, run
`measured_hold "$OUTPUT" "$JOB" ... --variant "$LABEL" --clips "$CLIP"`
as a module under `cluster.motion_pipeline`. This analyzes the final 0.4 s
of completed transports, including those that fail the settling check.
On each physics step, ask how far the previous object center would travel
if it followed the measured pelvis, the torso or the wrist for that step.
Differences separate base motion, waist rotation, arm motion and movement
of the object relative to the wrist. They sum to the measured displacement.
Use the projections along peak velocity to identify large movements and
the opposing corrections that cancel them. For two hands, read the two
decompositions separately. Each describes the same object.

These are kinematic contributions to observed motion, not causal effects.
Relative motion includes rotation in the grasp and compliance. Test a new
cue in simulation before concluding that a change would improve stability.

When an arm dominates the measured movement, try `loaded_swivel`. It uses
SSIK to sample both directions of the redundant arm coordinate during the
lift or terminal hold. The input is an earlier free trial with sustained
contact. Check the wrist target after smoothing and enforcing limits,
including half steps. Record solved samples and the remaining angular,
position and speed changes. A wrist target can stay fixed while an elbow
changes the whole-body response. These edits are to a previewed motion, so
check the approach again even when all early command frames match exactly.
Evaluate a matched parent, unmodified control and each new cue with
unchanged motor targets, goal clock and physics. Keep failed paths in the
trial record. A small wrist interpolation error alone is insufficient.

## Reaching after a measured start displacement

If the initial robot-to-scene transform is available, test whether it helps
to register the grasp again before issuing the command. Measure sensitivity
of the fixed command first. Use different starts for the comparison. In
`registered_reach` the planner receives a known displacement at reset. This
tests the geometric correction under exact registration. Sensor noise and
errors in object pose estimation are outside this test.

Translate the center of each active wrist opposite to the planar start
shift in world coordinates. Blend in the translation before closure and
retain it through the loaded motion. Compare a regularized, bounded
Jacobian solve with SSIK at the same wrist targets. For SSIK, sample the
redundant coordinate near the linear solution and verify each solution by
forward kinematics. A missing solution contributes no change at that knot.
Smooth both commands, bound the added joint speeds and accelerations,
then measure the remaining registration error at frames and half steps.
Retain the original fingers, stance commands, targets and preview clock.
Send no displacement estimate to the actor.

```bash
python -m "$P.registered_reach" "$BUNDLE" "$LOCKED" "$PLACEMENT_JOB" "$REGISTRATION" --seed "$SEED"
```

Use the four study files in the resulting period directories to compare the
demonstration, fixed correction, linear registration and SSIK registration.
Match the slot, start displacement, object and checkpoint across periods.
Report aligned and shifted starts separately. Recheck the whole episode,
including the approach before the nominal change, because of preview.
Keep alternative starts separate from the command-only export.

### Diagnose an IK miss

Run `python -m "$P.registration_probe" "$BUNDLE" "$LOCKED" "$PROBE"`
to compare candidate generators before investing in another rollout group.
It checks closure, the midpoint of grasp and first lift in the same world
frame. The zero offset is an identity check. The nonzero positions probe
all directions. Run numerical IK both with the command bounds and with
physical joint limits alone. A solution under the latter can still be
ineligible for use in a command. A numerical miss cannot prove that an
exact solution is impossible.

Compare the seven-axis solver with two factorizations. Locking shoulder
pitch moves the target into the frame of that shoulder. Locking the
terminal wrist rotation removes its rotation from the tool frame. Each
case keeps a six-axis chain fixed across samples, so preparation can be
reused. Check both factorizations at the parent configuration. Verify
every proposed pose with the articulated model and count a match only
when the wrist position error is at most 0.01 mm and orientation error
at most 0.00001 radians. Report solve time separately from checking,
smoothing and physical execution. This diagnostic stores no replacement
trajectory and cannot establish collision avoidance or grasp success.

### Test the chosen commands on fresh starts

Treat placements used to choose a reach as development data. Once two
exports pass review, use `python -m cluster.motion_pipeline.compare_exports
PRIMARY NARROW REGISTRATION OUTPUT` to seal a separate test. Check that
the accepted clips, actor, assets, timing and physics match. Preserve
each command's body angles, digit targets, clock and foot support proof.
Translate only the robot at reset, in the plane of the floor. Verify the
simulated initial poses and object independently of the requested shifts.

Each accepted clip has 30 new starts in a 9 mm disk. Pair the same
physical slot across two launches and balance which command runs first.
Keep two unshifted control slots and run the original commands on the
other clips. Commit to the two video examples by radius and order before
simulation. Inspect both camera views against the source at approach,
contact and carry. Score every pair with the previous strict and full
criteria. Report wins, losses and ties, including any missed carries or
near collisions. Keep the development and fresh counts separate. These
starts probe sensitivity to placement within a clip and do not test a
new scene, actor seed or demonstration.
