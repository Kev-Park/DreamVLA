# Video-conditioned physical grasp refinement: implementation supplement

The [root method document](../../GRASP_EXTRACTION_REFINEMENT.md) gives the
general reconstruction procedure. This supplement records the implementation
and diagnostic checks.

This is the task-agnostic procedure for turning a reconstructed human/object
interaction into a robot reference. A dataset's qualification status belongs
in its dated evidence bundle. For the six-motion study, require an assembled
`full_pickup_validation.json` and revalidate its digests before training.
Historical tracker runs predate this stricter requirement.

## Evidence and immutable inputs

Use the source video, calibrated scene, independent world-frame object track,
and grounded JOSH/Pi3X-to-Holosoma robot trajectory. Record their digests, joint
names, camera transform and source-time mapping. Preserve visual room assets
and native collision geometry separately; both must refer to the same scene.
Retain the raw retargeting as a soft pose prior, not collision-free ground truth.

Inspect the full source sequence and synchronized three-panel comparisons:
source video, reconstruction from source camera, and an alternate camera.
Use initial/contact/final sheets plus dense views around acquisition and release.
Read contact geometry, support and continuity together with the visual evidence.
A close wrist, closed hand or animated object is not evidence of physical pickup.

## Attributed grasp proposal

Identify source-supported hand/object regions and task timing from image/depth
correspondence and geometry. Fit opposing/contact-normal-compatible fingers
and wrists to these regions. Keep the robot embodiment and joint limits exact.
Use an isolated native hand/object fixture to measure whether a proposed grip
actually supports the unchanged object mass under gravity. Save physical joint
states, absolute motor targets, contact forces and object motion separately.
An isolated fixture can reveal a useful grip despite an invalid donor body pose;
transfer only its attributed hand/wrist relationship, never the invalid body.

Physical finger poses and compensated motor targets are distinct channels.
Do not substitute one for the other or reset a motor proposal around physical
zero after a measured grip has established its absolute preload. Hash the exact
source packet and bind any transferred motor delta to that packet.

A measured loaded contact may contain numerical compression. For identical
geometry, source-bound nominal hand contact up to 1 mm can be retained during
proposal generation only when its measured retention/contact and hand/self
checks support doing so. Retain the same observed contact face and geometry
pair; a different rail or the opposite side of a thin wall is not equivalent.
Keep all raw penetration measurements visible. This does not authorize unwanted
collisions, change native contact physics, or relax the final native hand limit.
The static fixture's acceptance is never inherited by a full motion.

## Acquisition and withdrawal

Find a swept-clear open preshape outside the prop. Plan wrist translation and
physical fingers jointly between this preshape and the measured grip. Check
intermediate configurations, rather than independently accepting two endpoints.
Try the smaller fixed-orientation space first. If it fails, allow bounded wrist
rotation about the wrist center, with unchanged start/end grip frames. Derive
fallback exterior/upward travel bounds from the actual hand extent; a small
fixed Cartesian box may exclude a route over a rim. Keep the lower bound so
this does not invent an entry beneath a supported prop. Express
rotation/translation transport in the independent object's coordinate frame.
The diagnostic free-root transform used to query an isolated hand is not a
permission to move the actual robot root.

A loaded contact can lie in a narrow configuration-space basin. A reverse
constrained continuation toward the open preshape may propose an escape route;
its reverse becomes an acquisition proposal. Local numerical inequalities and
tangent constraints guide this search, but every saved edge and the dense
quintic interpolation must pass the separate geometry validator. A failed
bounded search proves only that this search failed, not that the grasp is
physically impossible. Preserve failed search reports and exact source revision.

Bind minimum durations to physical finger, wrist translation and wrist angular
rates. Never compress an entire arm return because a finger opening was extended.
Use an explicit, stationary, source-end timing extension where justified and
record repeated source frames. Keep object poses and source-time correspondence
fixed. Reverse an acquisition route only as a release proposal; dynamic load
transfer may make that route fail despite geometric reversibility.

## Body trajectory and local repairs

Fit wrist/finger targets to the dense robot prior with hierarchical, windowed
trajectory optimization. Permit larger changes near the interacting effector
and smaller changes in distant body parts. Preserve joint/rate bounds, native
geometry and supported feet. A documented arm-only failure may justify a bounded
coherent root/support adjustment; scene/object references remain fixed and the
root displacement must be explicit. Do not solve contact by silently moving
an object, disabling a collision pair or making a rigid hand attachment.

Use full-body support fitting when arm reach is insufficient. Recheck acquisition,
transport, placement, finger opening and withdrawal at subframes. Preserve the
validated prefix for release-only repairs. A measured tracking-error scenario
can predict native clearance issues, but is an initialization/constraint proposal,
not a simulator certificate and not evidence of robustness to unseen errors.

After release, avoid preserving obsolete world-wrist targets at the expense of
an implausible torso. If source review supports an initial upright standing
upper-body pose, it can supply a neutral-return prior after full departure.
Keep root, legs, fingers, independent object and earlier poses unchanged in this
bounded repair; polish its declared interval and review the actual final frame.
A delayed or asymmetric return remains an explicit fidelity limitation.

## Offline geometry-projection synthesis

A task-reaching native replay may still have excessive hand penetration. Instead
of following the object's pose error indiscriminately, an optional diagnostic
projects the arm targets against measured object/finger geometry. Predict one
physics step using the reference body velocity, measured finger velocities and
free-object velocity. Linearize controllable contact distances with calibrated
body Jacobians. Solve a bounded, pose-retaining arm correction, then requery the
nonlinear geometry. Preserve root, legs, waist and finger drive commands.

This is an oracle for offline trajectory generation. It is not installed in the
tracker, cannot directly qualify a pickup, and must not substitute the measured
object path for its independent reference. After an initial projection-before-acquisition trial
prevented the grip from forming, the next diagnostic preserves acquisition and
only activates after 50 ms of bilateral hand contact with both measured and
reference object lift above 3 cm. These are attributed synthesis settings, not
new policy observations, rewards or success thresholds. It retains the source
32-repeat scene layout, with most slots serving as unchanged baselines.

The tested diagnostic limits arm
correction to .18 rad, residual rate to 2 rad/s, and only acts for an object within
5 cm of its reference; it never chases a dropped object. Its linear solve can be
infeasible, and its geometry is only a prediction of the next native step. Keep
solver failures and both input/output depths visible. Existing simulator physics
and final mechanical limits are unchanged.

Record all body targets and motor commands. If useful, materialize the body
sequence with a downsampling-error report, synchronized comparisons and nominal
checks. Independently repeat the fixed motion with the oracle removed before
any promotion. Failure of the fixed replay invalidates the witness even if the
feedback rollout itself looked successful.

## Independent qualification and training

Render every persisted parent/candidate with identical cameras and source-time
mapping. Save collision, joint/continuity, foot-support and contact reports with
raw states and checksums. Review semantic approach direction, plausible contacts,
unsupported transport and the entire ending; source-wrist deviation is an
indicator, not a hard fidelity verdict. Never promote from solver completion,
nominal zero collision, static retention, or a small final object error alone.

Run the full approach-to-release motion with native room/robot/object colliders,
unchanged gravity, masses and hand actuator limits. The object is initialized
once and remains freely simulated: no hand attachment, subsequent pose writes,
artificial support or diagnostic body feedback may qualify it. Bake selected
hand commands into a fixed reference and revalidate with zero residual probe
controls. Retain independent dense native collision/contact evidence and the
unchanged terminal hold. The existing native hand limit is 3 mm; unwanted
contacts retain their existing 1 mm limit. These simulator tolerances are not
permission to enlarge reconstructed geometry intersections.

`pickup_training_gate.validate` requires six individually hash-bound native
witnesses, matching exact references/assets, plus their mechanical and visual
proofs. It fails before pilot/training GPU allocation if any are absent or
changed. Body-prescribed pickup witnesses do not establish free-body balance,
policy task success or robust execution. Trained-policy behavior remains subject
to the user's review restriction.

For eventual training, the user approved rewarding desired physical finger
poses while retaining the existing motor commands, observations and actions.
Hand/object reward weights remain 1/2. This reward change is implemented but
must not bypass the six-motion physical pickup prerequisite.

## Implementation map

- `grip_initialization`: attributed unqualified physical/motor packet reader.
- `grasp_approach`: swept preshape and approach/withdrawal clearance proposals.
- `grasp_configuration_path`: bounded checked configuration-space planning.
- `prepare_native_acquisition` and `native_grip_acquisition`: checksum-bound
  extended-hand insertion/closure diagnostics, matched closed-initialization
  controls, closure ordering and measured-posture preload proposals. Entire
  acquisition and loaded-hold geometry remain separate reported quantities.
- `grasp_motion_targets`: dense world-wrist/physical-finger/motor-target export.
- `restore_loaded_grasp`: exact target restoration to expose reach obstructions.
- `fit_supported_grasp` and local/window polishers: body/support/contact fitting.
- `refit_contact_transition` joins the free approach to a loaded grip. Check
  both the size of a wrist step and the duration of near-surface travel.
- `replay_registered_grip` registers corresponding load-bearing patches and
  event times from a measured donor. `support_grip_path` fits bounded pelvis
  translation, legs, waist and arms together after attributed reach failure.
  Inspect `fit.npz`, ankle poses, support and both scene views.
- `fit_grasp_clearance` tests local passage, load transfer, wrist displacement
  and motor adjustments. When a fingertip rolls off an edge, use the other
  measured brace as a pivot. Express its anchor in the object frame and
  compare contact normals before and after the turn. When both wrists
  accelerate abruptly together, filter their common translation. Always
  recheck the achieved poses after joint-limited IK.
- `contact_clock` can redistribute extra settling time after measured release
  without changing which source frames the robot poses correspond to.
  Preserve the loaded prefix and verify the original physical/motor channels.
  `freeze_contact_proposal` exports one choice for independent replay with
  all diagnostic controls removed.
- `restore_reviewed_neutral_return`: explicitly source-reviewed post-release prior.
- `prepare_collision_feedback_synthesis` / `pickup_collision_feedback`: unqualified
  predictive geometry-projection trial; `materialize_synthesized_body` freezes
  body commands before an independent no-feedback replay.
- `prepare_worker_review` and `tracker_render`: immutable paired comparison exports.
- `audit_pickup_repeats` checks an entire group of identical reference replays.
  It counts task completions, survivors of the native depth check, and those
  also passing dense geometry. Environment slots in one simulation need not
  be independent. Treat the counts as descriptive of that run.
- `tracker_pickup_probe`, native audit modules and `pickup_training_gate`: distinct
  physical measurement, independent screening and fail-closed training admission.

Use fresh output directories, exact source revisions and explicit failure receipts.
Never overwrite a parent or reinterpret a diagnostic as a qualification.
