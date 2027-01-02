# Video-grounded grasp extraction and refinement

The procedure below is independent of the object and task. Capture-specific
results belong in a dated progress journal. Check the signed-off evidence for
each clip and the assembly receipt before using a batch for training.

Once a free tracker is available, follow
[Refining a demonstrated pickup for a free humanoid tracker](cluster/motion_pipeline/CLOSED_LOOP_REFINEMENT.md).
It separates controller commands from physical targets and checks hand
clearance, loaded transport, settling and the complete robot geometry across
paired executions. Keep diagnostic command banks separate from training data.

## Short procedure for a new demonstration

1. **Recover the interaction in one world frame.** Register the room, moving
   object and person against the original camera. Use the recorded depth and
   outline tracks to distinguish a moving object from a static reconstruction.
   Retarget the dense pose and ground the feet. Keep the source time of each
   sample through any retiming. Mark the active hands, side of approach, load
   transfer and whether the object ends held, released or resting on a support.
2. **Review the route before touching the solver.** For the parent and each
   candidate show the source, original-camera robot and an oblique robot view
   at the same instants. Inspect approach, contact and departure plus adjacent
   frames wherever the wrist or torso changes rapidly. Keep both synchronized
   videos and contact close-ups. Use a few relative reach and hand-orientation
   observations when the route is wrong. Use the dense motion everywhere else.
3. **Find an executable grasp geometry.** Use the object's actual collision
   surfaces and the articulated hand model. Respect the intended side, approach
   direction, aperture, opposing normals and available finger travel. Check the
   entire finger sweep, including disengagement. Preserve physical finger angles
   separately from position commands that compensate drive load.
4. **Fit the join over time.** Use `refit_contact_transition` for a jump between
   free reach and a loaded pose. Give free fingers a positive clearance margin
   from obstacles and the body. Count time spent within a few millimetres of a
   surface even when signed distance stays positive. Check position, velocity
   changes and jerk across both boundaries of the edit. Retain wrist poses
   under load. Start with the arms. If they cannot counter a torso snap, record
   the arm-only residual, then allow a small penalized waist adjustment while
   retaining the other hand, feet, object and scene.
5. **Localize contact errors in a native replay.** At the first failing instant
   compare actual side, gap, surface normal and force. A reported separation
   belongs to the collision solve. Reconstruct its incoming fingers and object
   with the prescribed body at the preceding command time. The post-step pose
   may already have separated. Cross-check the geometry against native cooked
   hulls before acting on a normal. If digit flexion cannot open the measured
   gap, use the upstream joint Jacobian in `prepare_load_relief`. Preserve the
   successful prefix and reject a local improvement that causes a later slip.
6. **Distinguish lifting from release.** Compare object support load with hand
   load, including the transition when both are active. For a supported finish,
   `prepare_load_transfer` fits both wrists over one time interval. It can test
   a slower descent, a shifted finger-opening curve and a smooth exit. If the
   support is a lattice or handle, check the insertion and exit corridor as
   well as grip pressure. A change to either hand can affect the other hand.
7. **Verify independently.** Keep hypotheses in a diagnostic bank. Freeze
   the selected arm path and motor curve with `freeze_contact_proposal`.
   Run a fresh ordinary replay with zero residual, free object, gravity, native
   scene and unchanged actuators. Require the task and contact audits, continuity
   report and another visual review of that exact replay. Re-evaluate every
   exported change. Preserve unsuccessful proposals as diagnostics, with no
   training eligibility. Only the hash-bound assembly of independently reviewed
   traces can unlock training. Even this test prescribes body tracking and
   cannot certify free-body balance or learned behavior.

Current module contracts, diagnostic limitations and implementation notes are
recorded in [the motion-pipeline supplement](cluster/motion_pipeline/GRASP_EXTRACTION_REFINEMENT.md).

For the empty-hand return, compare a joint-space shortcut against the prior
path traversed at the observed pace. Measure clearance on both before fitting.
An arm can start and finish clear while the direct route passes through the
prop. Preserve the safer route as a seed, fit through the entire withdrawal
and check for recontact, abrupt reversals and hovering after release. Record
where the source ends and any extra settling motion begins.

### Choosing the next edit

Compare one parent with one candidate at identical **video times**. Begin with
the last free reach, the first clearly loaded pose and the handoff or held
endpoint. Scrub adjacent frames at any apparent snap, grazing path, changed
route or unexpected release, including a view from the far side of the contact.
Record the video time separately from simulation time. A still image after the
last recorded frame gives no evidence about the demonstrator's subsequent
motion. Preserve the original footage and any extra robot settling time.

| Observed failure | Measurement that distinguishes it | Smallest useful edit |
|---|---|---|
| A hand slides across an unrelated surface | Minimum gap, dwell near the surface, tangential displacement, hand side in both views | Raise the free route, keep the grasp and check the entire swept hand |
| A joint snaps into the grip | Onset of the velocity change relative to first contact, arm-only and whole-body forward kinematics | Smooth the transition while protecting the loaded transform. Add waist motion only with evidence that arm-only fitting failed |
| A loaded pair twists apart | Relative positions and rotations of both tool frames in the object's frame during stable carry | Use the stable pair as a prior through setdown. Verify actual support before relaxing the hold |
| A surface catches a withdrawing digit | Incoming contact normal and the closest points on the digit and obstacle during exit | Separate along the opening axis until clear, then cross the edge. Check the remaining digits and the opposite hand |
| A fast segment fails briefly despite plausible geometry | First failure time in the native trace, tool velocity, joint headroom and replay on a slower clock | Resample the affected interval on a common clock. Preserve the rest of the spatial path and report dilation |

Use `prepare_setdown` for the paired landing prior and `refine_supported_route`
for residual contact or reach errors. The latter regularizes the correction
over time to preserve working motion. Its reach correction uses measured
horizontal endpoint error to propose a robot displacement. The object remains
independent. A wrist translation along a measured normal is a local prediction.
As soon as contact moves the object, check the full system again. Repeated
failure on opposite faces of a narrow opening calls for reassessing the grip
or insertion direction.

After a supported release, inspect the whole return in both cameras. A hand
that returns to the rim or passes through a hip needs a separate unloaded
window. For `refit_contact_transition`, disable the approach fit and supply
`unloaded_evidence`, the start and end times, and a `withdrawal` list of
time fraction, reach progress and rise above the chord in metres. Start after
the last required contact. Use the recipient's own departing and neutral poses
as boundaries, keep the loaded prefix unchanged and check the entire swept
hand against the scene, object and body. Review departure speed and the
largest subsequent step in addition to contact accuracy.

Use `contact_clock` to test time changes without a separate solver for each
clip. Specify a smooth ramp in, plateau and ramp out in seconds on the current
motion clock, plus a signed number of 30 Hz frames. The map must be monotone.
It advances root, body, physical fingers, drive commands, independent object
and source video together. Retain an unmodified control. Check the motor
response separately if the speed changes under load. Bind the chosen schedule
to the actual reference file and replay it again at nominal simulation speed.

Report how often the **same commands** complete the task separately from
the best observed trial. A set of different proposals provides no estimate
of repeatability. Distinguish geometry measured against the source object
track from geometry measured against the freely moving simulated object.
Position differences matter for downstream reference tracking. Check geometry
at the contact solver and after integration. A small final position error does
not compensate for an over-limit contact or missing pickup.

### Reuse a good grip across related demonstrations

Look for a stable interaction on a similar object when opposite sides of an
opening keep catching the same finger. Measure the swept finger width against
the opening before running more variations. In both camera views, check that
the alternate contact surface permits the same action and the same hands and
respects the approach side. A different surface can be appropriate even when
the demonstrator's finger placement is occluded. Reject an alternate grip
that changes the task or requires a shortcut through an obstacle.

1. Find a donor with measured contact through the unsupported interval. Record
   its exact reference, audit and source scene. A donor with a good carry and
   a bad release supplies only a hypothesis. Match the hand calibration, object
   axes and corresponding **load-bearing surfaces**. The current
   `replay_registered_grip` accepts bounding-box spans differing by less than
   five percent along each axis. Similar bounds alone do not prove the surfaces
   match.
2. Express the wrists in object coordinates. Register the surface anchors by
   relative location on the two shapes, keeping the wrist-to-surface distance
   in metres. Interpolate orientations on the rotation group. Specify a
   monotone correspondence between observed approach, acquisition, departure
   from support, next support and release. The donor supplies the grip and
   opening sequence. Keep the recipient's world path, scene, video clock,
   stance and independent object measurements. Save physical finger angles
   and compensated motor commands as separate sequences.
   If both videos and pre-contact measurements show that a supported object
   stays still, inspect small drift in its estimated center. For starts at
   rest, `rest_correction` subtracts this drift from the registered wrist
   target in the recipient, accounting for the donor's own estimation drift.
   Freeze the bias just before load transfer and fade it out during the lift.
   The independent scoring target and free object are untouched. Reject this
   correction if the object is intentionally moved or if drift exceeds the
   small-motion bounds. A failed fit to a shifting guide can otherwise look
   like a problem with grasp strength.
3. Fit the arm path, then allow waist motion when the arm evidence warrants it.
   If the elbows reach their bounds and the residual persists, record the
   unsuccessful fit and use `support_grip_path` on the affected interval.
   Preserve the root orientation and endpoints. Refit translation and body
   joints together against the original ankle poses, wrist targets and
   clearance, solving for joint range and rate bounds simultaneously. Check
   actual foot displacement, floor contact, endpoint error and continuity
   after the nonlinear update. Projection of a large step onto independent
   limits can move a planted foot. Report the largest root shift and inspect
   both reconstructed views for torso motion and unwanted contacts.
4. If a digit is still catching, isolate the first erroneous contact. Use
   `fit_grasp_clearance` with a few physically interpretable adjustments.
   A narrow opening calls for centering the digit's swept plane. A stable
   lifted grip that twists during setdown calls for preserving the two wrist
   transforms from a stable instant. For a load spike at support, try small
   shifts along the measured normal and relax the implicated finger as the
   support takes the load. Preserve the control case, clip all editable
   commands to their limits and record the time intervals and design seed.
5. Stop varying a parameter when the same physical obstruction recurs. Change
   the proposed contact surface or reach strategy, or flag the demonstration as
   unresolved. Revalidate the exact exported commands in an independent full
   replay. No donor contact, solver residual or diagnostic trial counts as a
   passing recipient. Review the final departure and held endpoint on video.

For a batch, record the approach side, active hands, support transitions,
contact patches, timing correspondences, first failing pair and source of
each decision as data. Use the same solver and audit scripts across clips.
Retain the chronological parent and candidate comparisons. Report the number
of passing repeats for a fixed proposal and the number of distinct proposals
tested separately. If only selected traces received the dense audit, report
how many were audited and avoid extrapolating their results to other trials.

## Inputs and coordinate contract

Keep the source video and timestamps, camera calibration, global scene and
object tracks, dense human/robot retargeting, robot kinematics and collision
shapes, joint/actuator limits, and object mass/inertia/material assumptions.
Bind every input by checksum. Keep camera, scene, object and robot transforms
explicit; never repair a grasp by silently moving its object or obstacle.

The dense body motion initializes and regularizes the solution. It is evidence,
not ground truth: retargeting can introduce reach, support and contact errors.
Human fingers do not directly determine an executable robot hand posture.

Bind both hardware joint ranges and the native controller's actual position-
target bounds, and apply them to different channels. A soft command clamp can
exclude straight or maximally opposed finger poses that remain physically legal.
An unladen aperture at such a pose is not automatically commandable; project its
motor proposal into the native target range and recheck approach/withdrawal.
A loaded physical pose can lie beyond that soft margin through contact
deflection while its motor command remains bounded. Preserve the attributed
physical-pose/motor-command pair rather than clipping the physical pose into the
command range. Never enlarge controller limits to excuse a planning mismatch.
Physical legality, unloaded reachability and loaded contact each need their own
native evidence.

## Ground objects and establish contacts

1. Verify scene support with contact-free settling. A visible surface or collider
   flag is insufficient. Test the actual destination support as well as the start.
   If an estimated object frame needs calibration, apply an attributed, coherent
   correction to the complete track; do not blend between incompatible frames.
2. Review synchronized original/source-camera/alternate-camera views. Attribute
   the manipulated object and active hands, acquisition, unsupported transport,
   load transfer and withdrawal. Resolve occlusion with geometry and neighboring
   frames. Record uncertainty and the source evidence for contact annotations.
3. Generate embodiment-specific object-relative grip hypotheses. Fit opposing
   contact surfaces/normals with the actual hand geometry and joint limits. Keep
   the approach aperture clear. Reuse a measured grip only on compatible geometry,
   refit it there, and transfer neither the donor's task trajectory nor its timing.
   Register by measured geometry centers in explicit object axes: asset body-frame
   origins can differ by centimeters even for apparently similar objects. Use the
   target's real joint limits when fitting fingers. Load-bearing donor contact
   filters identify which digits participate; a merely nearby unused digit need
   not be forced into contact. A donor with a demonstrated carry but a failed
   body-clearance/release audit can supply a labelled grip hypothesis, never an
   approved motion or inherited task result.
   Check what each nearest surface can actually support. For example, a nearby
   upright in an open container is not interchangeable with the underside of its
   rim. Select contacts using the visible interaction, accessible geometry,
   gravity/load direction and neighboring non-contact clearance. Refresh this
   attribution over simulated states; a nearest-feature switch can expose a
   marginal grasp even when its average contact looks acceptable. Diagnose the
   hand/object interface in close-ups as well as full-scene comparisons.

   Counter-opening drive commands measured in one loaded/interlocked grasp do
   not automatically transfer to a newly cleared geometry. Test the unloaded
   acquisition dwell explicitly. Start a new grip from its desired physical
   posture, then propose actuator preload using the contact-distance Jacobians,
   opposing pressure and estimated object weight. Bind the actual stiffness,
   effort limits, mass and normal directions. This approximate static force
   allocation is a hypothesis: native acquisition and transport can reject it.
   Independent joint motor references provide a richer offline synthesis space
   than coupled digit closure actions; keeping them in reference data does not
   enlarge the trained policy's action space.

4. A static hold may reject a hypothesis cheaply; it cannot approve a pickup.
   Artificial-support or collider-isolation fixtures must remain labelled and
   separate from the final complete-scene replay.
   Screen settled simulated finger/object geometry as well as retention: a thin
   rail can otherwise reward an interpenetrating grip. Reject unsafe donor
   samples even if their enclosing motion lifted the object. For bimanual hooks,
   one measured load-bearing digit patch per hand can be legitimate; do not force
   unsupported extra digits into contact solely to meet a patch count.

   Rebase a successful physical posture separately from its fourteen motor
   targets. Diagnostic opposition already contained in that posture must not
   be applied twice. Bake a screened command into the existing reference-data
   interface exactly once; keep the six residual closure axes separate. Validate
   a new complete replay with zero extra closure commands before promotion.

   An isolated hold must actually load the hands: check the object against the
   global fall-catch floor as well as the withdrawn temporary support. Raise the
   complete diagnostic robot/object pair together when necessary, preserving
   relative geometry. Never install that isolated placement in a task motion.
   Match the load test to the task, rather than assuming that a small wrist
   wiggle exercises a fast lift adequately. One diagnostic rigidly transports
   the isolated wrist pair along the attributed six-dimensional object path,
   keeping body articulation static and the object free. This tests load
   capacity separately from acquisition, arm deformation, obstacles and release;
   it still cannot qualify the full motion. Bind the load interval/reference by
   checksum. Preserve exact-command repeated controls to expose sensitivity to
   contact initialization and numerical/cohort placement.
   Screen small six-dimensional load disturbances and inspect native finger,
   object and self-contact geometry. A settled equilibrium can have a small
   attributed registration bias relative to an initially supported pose; report
   that bias separately from disturbance response and retain the original score.
   Do not register away a drop, drift, or unsupported large orientation error.

   Reject body/room failures in the isolated pose as body seeds. An independently
   measured safe native hand/object grip can remain a labelled grip hypothesis;
   its new task body pose still needs full retargeting, support and clearance.

   Validate that isolated arm registration realizes the intended hand frames
   more accurately than the available contact margin. Millimeters of wrist IK
   error or degrees of orientation error can invalidate a submillimeter grip
   proposal even when a broad reachability check passes. Use arm redundancy
   first, then explicitly bounded waist/root redundancy for an isolated hand
   fixture if needed. Record its displacement and never transplant that fixture
   placement or infer grounding from it. Full task retargeting must independently
   preserve its scene, foot support, motion continuity and source fidelity.
   This distinction never transfers acceptance to the complete trajectory.

## Fit the motion with minimal changes

Construct dense wrist, physical-finger and contact-patch targets from the source
motion and object-relative hypothesis. Preserve distinct approach directions,
task ordering and timing. Do not replace all demonstrations with one template.
Open before retracting after supported load transfer; use the source-retargeted
neutral posture rather than an endpoint already contaminated by a previous hold.
Keep the clear open-hand insertion offset separate from the closed grasp. Fade
that offset out during closure; carrying it through the loaded motion would
displace the wrist from the independently measured contact-patch hypothesis.
Before wrist arrival, use the open hand's swept geometry to keep the approach
clear. This is distinct from changing an unreachable loaded target. Verify that
an approach projection leaves every loaded target bitwise unchanged. Diagnose
premature one-sided pushes from actual object displacement before opposition,
not solely from the final planned closed pose.

Optimize active arm/finger joints first with bounds, pose retention, velocity
and acceleration costs, geometric clearance, contact proximity and normals.
Use overlapping local windows and endpoint constraints so a correction cannot
export a collision or discontinuity just beyond its window. Refresh nearest
surface witnesses; avoid pinning contacts to arbitrary mesh-band indices.
When a seed already violates velocity limits, size the restoration trust bound
from the measured excess: a smaller fixed bound can make the local QP infeasible
even though a nearby rate-feasible motion exists. Keep actual joint/rate bounds
hard and evaluate nonlinear geometry independently. Retire stale edit intervals
and parent-bound tracking-error scenarios when replacing an entire grasp; retain
their checksummed provenance. A fresh replay must establish the new errors.

For an already working loaded grasp, constrain wrist position/orientation inside
the arm/waist QP rather than freezing every arm joint. This permits redundancy to
clear the torso while preserving loaded hand geometry. Include the earliest
observed object transport if a historical contact interval starts too late.
Verify task Jacobians numerically; restoration slack cannot certify clearance.

Free passive-arm or waist joints only when an attributed obstruction requires
them, with stronger retention. After documented arm-only reach failure, a small
coherent body placement correction or supported crouch can be proposed. Preserve
world scene/object references, explicitly record root displacement, solve planted
foot support and audit the complete motion. Do not independently shift each pose.

During a rigid-object carry, preserve a demonstrated loaded finger posture and
object-relative wrist frame unless the video actually requires regrasping. A
collision optimizer can otherwise obtain a clean geometric result by opening
the fingers or moving the wrist away from the object. Record wrist-target error
throughout the carry and inspect its peaks beside the video. A soft target is
not an enforced grasp. Restore the requested wrist without collision penalties
as an explicitly failed diagnostic when necessary: this exposes the body
obstruction that the arm-only solve was hiding. The supported-body layer can
then clear that obstruction while planted-foot IK and arm IK preserve the grip.
Audit the actual resulting pose; the hypothetical gripper placement used by the
screening query is never installed in native physics.

Preserve a demonstrated acquisition prefix before correcting a later carry.
Choose a frame with actual required-hand contact and independently checked hand
geometry. A supported contact frame is only an acquisition hypothesis; sustained
unsupported contact is stronger load-bearing evidence. Keep all commands and
references through that frame bitwise unchanged. Derive both wrist frames
relative to the independent object reference at the same source frame, then move
them through a shared rigid scaffold. This starts continuously at the source
wrists rather than snapping toward the displaced simulated object. Retain the
source finger motor-reference posture, not an unlabelled mixture of physical
joint positions and motor targets. Blend back to the observed withdrawal only
after supported load transfer. Measure arm-only reach error before allowing a
strongly retained waist adjustment; keep the root and planted lower body fixed
at this level. Persistent reach or geometry failures remain unapproved and
require the next documented hierarchy level.

Native recorded body states are post-physics-step observations. Even when body
states are prescribed before each step, contact impulses can cause small body
deflections. Record those deviations instead of asserting command and realized
pose equality. Likewise, a replay-conditioned finger-error model can propose
small smoothed motor-target corrections, but its assumed local response changes
when contact topology changes. A predicted clearance reduction can lose
acquisition or create a different collision. Full native replays must accept or
reject such proposals; do not promote the linear prediction, a static grasp,
or a visually plausible independently animated object.

Separate free-motion posture tracking from contact preload. A motor-target bias
that holds a loaded object is not automatically appropriate along an unladen
approach. Preserve the fitted physical posture as a separate audit channel.
An acquisition-settling candidate can stop smoothly at the grasp on natural
support and settle hand tracking. A static motor-minus-physical offset contains
contact preload as well as load-dependent compensation; do not assume the whole
offset should be zero on support or fully applied along an unladen approach.
Compare explicit acquisition and loaded-stage schedules in complete replays.
A gentler acquisition preload may work while an additional loaded increment
hurts. Reference height can locate a diagnostic ramp, but does not measure actual
contact state. Keep the complete motor trajectory explicit through opening so
removing preload cannot inadvertently command reclosure. Bake any tested
closure offsets into the existing motor-reference data exactly once and qualify
the resulting reference with zero additional hand residuals. Resume transport
only after the settling interval; remove preload with the supported release.
This is a proposed timing/control-reference refinement, not proof of a grasp.
Maintain an explicit source-video time map so a pause or retiming cannot hide
source misalignment in the three-panel comparisons. New full native physics,
clearance, continuity and visual checks remain mandatory.

Account for the actual actuator dynamics during approach and withdrawal. For a
position PD drive whose velocity target is zero, damping introduces free-motion
lag. Its damping/stiffness ratio predicts the first-order lag in seconds. Check
that prediction against recorded contact-free physical joint errors before
using it. A joint-specific position-command feedforward term, equal to that
ratio times desired physical joint velocity, can compensate the damping without
changing gains or the controller law. Keep this term separate from contact
preload and from the desired physical pose. Preserve native target clamping,
effort and velocity limits; saturation and complete native contact behavior must
still be checked. A six-axis closure lead is not equivalent to fourteen
independent joint corrections when proximal/distal or opposition motions differ.

Apply temporal bounds in both directions before causal IK. A narrow loaded
grasp bound implies an earlier approach envelope under the same joint-speed
limits. Propagate that envelope backward rather than discovering an unreachable
one-frame transition after fitting the preceding poses. Reject conflicting
joint/posture/rate bounds explicitly. Do not enlarge physical limits or add an
absolute interior epsilon that can invert a narrow feasible interval.

When a constant placement correction breaks a floor reach, use a smooth,
localized root correction around attributed blocking contacts. Include the
planted-leg response while choosing its direction: moving the pelvis also moves
the knees. Preserve source placement outside that support interval and report
foot drift, root displacement, speed and acceleration. Refit a later release
against this new body reference, preserving acquisition and carry exactly.

Opening and withdrawal have different actuator constraints. Reverse the verified insertion offset as the hand opens, then follow the
observed withdrawal route. Check the intermediate aperture poses too: a clear
fully open hand does not establish a collision-free opening sweep. Preserve the
loaded prefix exactly and use a bounded minimal geometric correction of the
observed withdrawal when its arc crosses the object. Verify the resulting arm
IK and swept geometry; target-space clearance alone is insufficient. Time a smooth aperture
change using the real finger velocity limit; do not require fully straight
fingers if a smaller clear aperture suffices. Attribute any timing adaptation
relative to the source annotations and verify the departure visually.

Reject worsening optimizer steps. Audit intermediate interpolation independently,
including newly discovered unsafe times, rather than accepting convergence as
proof. Keep rejected drafts, parentage and the reason for each change.

For a late correction, declare its editable time interval and preserve all
outside poses bitwise. A withdrawal should follow the dense source arc rather
than a straight chord through its obstacle. If a compact smooth correction basis
stalls, use a sparse full-window restoration with the same joint, rate and edge
bounds. Temporary linearization slack helps solve an infeasible initialization;
it never relaxes the final exact clearance audit. Record solver residuals and
re-evaluate nonlinear geometry after every proposed step.

Check whether a blocking contact is controllable by the allowed joints. For
example, an object/pelvis intersection has zero arm-joint clearance derivative;
more arm windows cannot remove it. An attributed minimum constant body-placement
proposal can address that obstruction, followed by arm refitting and complete
support/clearance checks. Escalate a documented unresolved reach failure to the
next level of the hierarchy rather than repeatedly fitting the same frozen torso.


The supported-body solver can allow smooth pelvis translation and body-joint
changes after documented arm/waist failure, while hard foot and wrist-frame
constraints preserve contact geometry. Restore endpoint feasibility before
linearized clearance windows; infeasible window boundaries cannot be fixed by
repeating the same local QP. Check quarter-frame foot and wrist targets as well
as full-frame IK. Physical finger curves stay fixed in this stage. Skip only
optimizer rows invariant under its actual variables, such as fixed hand/object
contacts; retain every contact in independent audits and repair unsafe hand
geometry in a subsequent hand-editable window.

Preserve the entire attributed opening curve when registering a new grip.
Copying a new loaded posture only until release and then reverting to an old
opening curve introduces a boundary jump. Similarly, register a constant closed-
posture offset during release instead of blending each opening sample back to
its closed posture: that would inadvertently ease the opening twice. Native
float32 command identity checks need float32-scale numerical tolerances; this
does not relax physical collision, continuity or task thresholds.

Independent object support calibration is a separate reconstruction stage.
When synchronized video establishes that a prop is resting on a surface while
its estimated track floats, correct only its support-normal position against
that fixed surface, with a smooth attributed transition. Verify the support
footprint and preserve horizontal motion, orientation, source clock and scene.
Keep parent/candidate three-view comparisons and record the displacement. Then
retire old object-bound targets and regenerate them against the new fixed track.
Never replace the object reference with a failed simulator trajectory.

## Bounded measured-error windows

Keep physical finger planning states separate from the fourteen PD reference
commands. A clearance solver must add native finger tracking error to the
physical channel, not add it to an already biased virtual motor target. Build a
checksummed physical planning view and restore the exact original motor commands
when exporting a body-only correction. Otherwise a solver can appear to remove
collisions by changing a finger state that the controller never executes.

For a successful nearby carry with an unsafe supported release, preserve the
acquisition and carry exactly. Use the recorded physical fingers and correlated
object pose as a local obstacle scenario. Keep the independent object track
unchanged. The source task audit must establish the actual carry and stable
endpoint; report any supported-release oscillation explicitly instead of hiding
it in a changed reference. Reuse overlapping arm/waist windows with small
parent-relative joint bounds and exact finger/root/leg retention. Skip invariant
same-hand self-contact rows in this body-only layer, but retain them in audits.
Reject a pointwise IK result with a large residual or a large joint excursion,
even if its Cartesian target is clear. A bounded failure is preferable to an
unrecognizable motion. Native replays must verify a window's prediction.

If an individual digit wraps through a thin feature while the other contacts
carry the prop, test small post-acquisition opening changes using the existing
per-digit axes. Infer the offending digit from geometric reports and inspect
its load participation. Retention alone cannot justify a penetrating hook.
Opening one digit can also lose the object, so compare complete parallel trials
and audit each promising one. Do not modify torque limits or collision geometry
to make a trial pass.

Materialize selected preload or digit-control hypotheses into the fourteen
reference targets only after reconstructing their recorded controller reference
and native clamped targets numerically. Keep the physical plan separately and
report the interpolation error introduced by the 30-Hz export. Remove the
unmaterialized diagnostic shortcut, replay with zero additional hand controls,
and recheck mechanics and synchronized source fidelity. Equivalent samples do
not guarantee equivalent contacts. A changed interpolation or environment slot
can alter a marginal grasp, so preserve replay layout and report repeatability.
The main fourteen-joint field supplies the compensated motor reference.
For the current tracker the approved physical channel supplies the finger
pose reward target as well as geometry and rendering. Observations and
actions retain their existing motor convention. The hand and object reward
weights remain 1 and 2 respectively.

## Use physics feedback without disguising it

Replay the complete approach, acquisition, transport and release with a freely
simulated object, gravity and all intended scene collisions. Initialize the
object once per trial; never attach it, reposition it during transport, or add
hidden supports. Keep physical finger states distinct from virtual PD commands.
Record the exact command proposal and its actuator/range limits.

Assemble partial optimizers into the task's registered scene context before
allocating simulation. Verify ordered asset/reference slots and checksums; link
unchanged context rather than copying it. Keep a startup failure distinct from
a rollout result. A fatal setup traceback with zero cases is not a completed
test, even when the simulator process remains alive during failed teardown.

Diagnose failures from actual object motion, filtered contact forces, measured
finger motion/torque, support and collision geometry. A bounded search over the
existing closure controls and timing can test a hypothesis, but must be ranked
on full replays. Static retention and a low average position error can hide
knockdowns, loss of contact or a failed release. Recheck incumbents and numerical
sensitivity; one lucky contact trace is insufficient.
Mask additional closure commands on inactive hands and identify every search
trial by its exact raw-state filename and checksum, not a potentially repeated
profile label.

Proposal ranking must include lift/transport progress and contact retention:
position error alone can favor a short failed hop near the initial support.
Ranking remains a search heuristic, separate from the mechanical gate. Reusing
controls from an older motion supplies hypotheses only; rerun every outcome on
the exact new reference/asset hashes. Use immutable source exports during jobs.

Use the actual unsupported-carry mask for carry diagnostics. A simple
reference-height mask also includes a raised object resting on its destination
and the terminal hold, so a failed release can dominate that aggregate even
when the preceding unsupported carry tracks well. Reuse a support mask only
after verifying identical clocks and independent object-reference samples.
Keep final placement, release, contact, clearance and stability as separate
checks; a good carry alone does not qualify the motion.

Inspect drive saturation before testing small opening offsets. A large motor
overdrive can leave a finger at its effort limit after every small adjustment.
A diagnostic may instead propose selected joint targets from recorded physical
poses, measured damping compensation and bounded fractions of the recorded
torque/stiffness offset. Leave unrelated drives and the successful prefix
bitwise unchanged. These are time-indexed motor-reference proposals with the
same native gains and limits, not force-control commands or an exact inverse
dynamics model. Materialize a selected proposal and revalidate it afresh.

A failed release need not invalidate an independently observed carry and real
supported handoff as synthesis input. Require a sustained unsupported two-hand
carry, bounded tracking, adequate lift and sustained native support near the
destination. Exclude the later dragged/dropped object from local geometry
scenarios. Hold only the last bounded object error, fade bounded body/finger
errors during disengagement, and label the result as a hypothetical planning
scenario. It never supplies actual endpoint evidence. The same input can seed
a bounded independent object/room-clearance proposal. Fresh full-motion native
unsupported-carry, placement, collision and stability gates remain mandatory.

A tested timing or thumb-opposition adjustment can be materialized into the
fourteen reference finger joints. Preserve body/object clocks and inactive hands,
reconstruct its recorded controller reference numerically, and keep six-axis
virtual closure commands separate. Then repeat geometric/video checks and fresh
native replay with the diagnostic timing/opposition shortcut removed. An
equivalent command trace alone is insufficient: changed initial velocities and
contact sensitivity can change the physical outcome.

When measured finger motion differs enough from the plan to hit geometry,
attribute the time-varying error to its exact parent and control proposal. Use
that error as an additional clearance scenario in the next local optimization:
robot/self and robot/room throughout, and object clearance before acquisition.
Retain the nominal checks and intended grasp contacts. This is a local prediction;
only a new native replay can establish whether the correction worked.

For a close, complete carry, retain the correlated measured object translation
and rotation error as an additional scenario for non-grasp body clearance. Never
use a dropped object's path as an avoidance reference. Check the coordinate
conversion against recorded native object/finger states and restore nominal
state exactly between scenarios. After the annotated supported release,
hand/object clearance becomes active again. The independent object reference is
unchanged; this scenario predicts deviations rather than fitting them away.

Use attributed unresolved-contact reports to expand the passive-arm/waist
hierarchy when those contacts cannot be changed by the currently selected joints.
An object/hip obstruction still requires the supported body-placement layer.
Bind the failure evidence into the candidate metadata as well as the report.

When a measured carry already works, a body-placement repair must preserve it:
freeze physical finger trajectories through load transfer, retain the wrists'
world frames with arm IK, and allow the separately annotated withdrawal to be
refined afterward. Include between-frame body obstructions. During placement
screening, evaluate the proposed root rather than the fixed-root arm-window
interpolator. For gripper/lower-body clearance, preserve gripper world geometry
while moving the body in that screening query; then verify the real complete
kinematics, support and native replay. Screening geometry is never installed as
altered native physics. Record residual Cartesian error instead of claiming
perfect preservation from optimizer convergence.

Before preserving a fitted grasp, compare its actual wrist frames with the
requested measured-grip frames throughout approach and transport. A collision-
free fit can quietly miss an unreachable target by centimeters. Freezing that
fit preserves the miss, not the grasp. If arm and waist IK leave a documented
downward reach deficit, introduce the smallest smooth root-height correction
that satisfies the measured depth needs, with explicit displacement provenance,
fixed scene/object tracks and planted-foot IK. Bound total root velocity and
acceleration; do not blur away the required reach depth. Restore the dense wrist
targets continuously through the approach after this support change, not only
at first contact. Recheck the full nonlinear reach and all geometry afterward.

Separate invariant loaded-contact geometry from repairable body obstructions.
When the wrist frame and load-bearing digit posture are fixed relative to the
object, their contact separation is not an available arm-IK degree of freedom.
Do not simultaneously demand that this measured contact separate and that the
same grasp remain fixed. Keep it in the independent geometry/physics audit and
reject excessive penetration there. Repairable shoulder, hip, room and unused-
digit collisions remain active; after release the hand/object separation is
editable again. An invalid fixed grip needs a new grip hypothesis, not repeated
body-clearance iterations or a relaxed acceptance threshold.

Respect repair ancestry when composing candidates. A later active-arm-only pass
can inherit an earlier documented passive-arm correction. Walk checksummed
initialization receipts to the exact paired parent, accumulating only those
attributed freedoms. Compare state arrays exactly when serialization alone
changes a file checksum. Never solve an ancestry mismatch by widening a numerical
tolerance or silently permitting all joints.

The current probe externally prescribes the root and body while simulating hands
and object. It tests manipulation under ideal body tracking, **not free-body
balance, a trained policy, or real-robot executability**. Preserve that limitation
in every report. Any missing native collision shapes also remain explicit:
absence of measured force does not prove visual nonintersection.

Distinguish feasible-trial evidence from repeatability. Preserve all identical
replays and report failures as well as a passing case. A selected successful
trace does not establish a robust policy or deterministic simulation. Diagnose
acquisition, retention, clearance and supported release separately rather than
ranking every failure solely by mean object error, which can prefer a motion
that never lifts the object.

### Attribute failures before changing the grasp

Keep a measured retained grip as an explicit positive control when searching
new preshapes. Store its contact-deflected physical posture separately from its
motor position target, retain the exact acquisition/settling protocol, and test
zero added controls. A generic geometric template search that loses the known
grip has not established that the object is ungraspable. In an isolated screen,
score enabled hand/object and hand/self geometry separately from the disabled
body/room fixture geometry. Preserve both reports: neither a fixture pose nor
its disabled collisions may be inherited as a valid task body pose. A plate
withdrawal test must start clear of the global fall-catch floor; otherwise the
floor can masquerade as hand support.

Use measured native contact forces to identify load-bearing pads. Inspect
contact-distance derivatives before choosing a digit correction: for a finger
wrapped around a rail, further closure can increase clearance while opening
can drive it through the rail. Keep the unchanged source control in the sweep
and reject corrections that clear geometry by losing the object.

When the measured loaded wrist itself is unsafe, exact wrist preservation is
the wrong repair constraint. Permit small, pose-preserving arm/waist windows
around the attributed contacts, while keeping root, legs, independent object,
scene and motor targets fixed. Constrain proximity of the observed load-bearing
pad on each required hand. This is a local repair hypothesis, not a claim of
force closure. If no bounded repair exists, revise the grasp rather than
relaxing the independent collision gate.

A correlated native-error scenario should include after-step body joint and
root-pose errors as well as fingers and object. Verify that applying the scenario
to its exact parent reconstructs recorded native poses at the sampled times;
check rotations as rotations, not only quaternion coefficients. Small body
deflections can change a millimeter-scale contact prediction. Verify important
distance Jacobians against finite differences on recorded bad states before
spending additional optimization rounds. The scenario remains local to that
parent and is retired after revision; fresh simulation must measure the new
errors. Never replace the independent object path with a simulated failure.

Keep acquisition pressure and later six-axis closure proposals on separate,
recorded smooth clocks. A load-sharing correction is a time-varying action
through the existing hand interface; applying it during acquisition tests a
different hypothesis. Preserve the unchanged control and exact repetitions,
and report the full population rather than only its best outcome.

After observed stable load transfer to a support, freezing all fingers can
prevent safe disengagement of a wrapped digit. Permit bounded finger and arm
windows there, preserve the earlier acquisition/transport prefix, and bake
physical finger deltas plus the existing damping compensation into fourteen
motor-reference trajectories. Keep actuator gains, limits and policy outputs
unchanged. Support proximity, supported force, independent object position and
the source video must agree about the load transfer; a late support annotation
can leave an earlier contact unrepairable. Report that remaining contact rather
than promoting the locally clear suffix.

During native prescribed-body replay, explicitly flush articulation kinematics
after state writes and before collision solving. Record native contact
separations alongside independent geometry measurements. Account for their
collision-stage versus post-step timing. If measurements disagree, check frames,
geometry cooking and state synchronization before changing the motion or any
acceptance limit. Do not replace a visual/intersection check with a favorable
force-only result.

Separate three quantities throughout refinement: the desired physical finger
pose, the position-drive command, and the measured physical finger pose. The
hand-pose tracking reward uses the physical reference, not the compensated drive
command (user-approved on2026-12-30). Keep the motor reference for actuation and
the existing policy observation; keep hand/object reward weights at1/2. Legacy
single-channel files fall back exactly to their prior finger reference. This
distinction changes the reward target deliberately and must be recorded in run
provenance; it is not a behavior-preserving comparison with earlier training.
A loaded position drive can saturate, so its command-to-pose discrepancy is not a
constant kinematic offset that remains valid after a large correction. One
bounded alternative initializes the physical path from the measured fingers,
repairs contact geometry in short overlapping windows, and reconstructs motor
targets from the repaired pose, recorded drive torque divided by stiffness, and
desired velocity multiplied by damping/stiffness. Retain native bounds and gains.
This is an approximate local inverse of the existing drive, not an exact
inverse-dynamics solution. Limit prediction passes, re-simulate, and replace the
error scenario with fresh measurements. A clearer grasp that drops its object
fails; a retained object with deep contact also fails.

Independently validate supported object orientation. A monocular estimate can
tilt an object that the video shows resting flat. Keep its measured horizontal
heading and support clearance while aligning the actual support face, attribute
the correction to the support/video evidence, and refit the associated wrists.
Preserve the later free withdrawal instead of rigidly coupling it to a resting
object. Test the corrected reference against the original scene; never move the
support to make an inconsistent estimate fit.

Observe an additional two-second terminal hold with unchanged final robot and
hand commands and a free object. Distinguish a settling transient from sustained
slip or a delayed drop. Report this diagnostic tail separately from video timing;
it does not alter the source motion or train a new hold phase. Audit every saved
physics state and native contact-separation peak, not a subsampled favorable
frame. Repetitions characterize numerical/control sensitivity; an individual
feasibility witness is not a robustness or trained-policy success rate.

An optional offline synthesis experiment can use bounded object-correlated arm
corrections to propose a new body trajectory. It is not a fixed-reference pickup
witness. Record commanded body poses separately, quantify downsampling error,
freeze them into a new reference, and replay without feedback before considering
qualification. The training gate rejects feedback-assisted synthesis directly.
This experiment is not adopted as the default: the tested batch did not pass
the full mechanical gate.

## Promotion evidence and outputs

Every persisted motion candidate needs paired parent/candidate videos with the
same synchronized original, source-camera and alternate-camera panels; three
matching time samples; additional acquisition/release views where needed; and
quantitative collision, continuity, support and contact reports. Inspect full
playback as well as comparison sheets. Include actual simulation states, not
only the independently animated reference object.
Display measured object bounds separately from reference bounds. In the current
review renderer, orange denotes the measured object and cyan the independent
reference; this prevents dark dropped objects from disappearing against a dark
floor while the reference continues along its scripted path.

Publish physical reference trajectories, separate tested control proposals,
scene/object assets, source and transform provenance, raw physics traces,
checksummed reports, and review artifacts. Promote only when the full task
matches the video and the physical/contact/clearance checks agree. Bind approval
to those exact references and assets. Start tracker training only after every
included motion passes; preserve the accepted training recipe and the parent
motions for comparison.

Implementation entry points are under `cluster/motion_pipeline/`:
`grasp_motion_targets.py`, `native_grasp_contacts.py`,
`constrained_pickup_refinement.py`, `transfer_pickup_grasp.py`,
`tracker_pickup_probe.py`, `audit_pickup_trial.py`, and `tracker_render.py`.


## Physical geometry, motor proposals and validation scope

Geometry and pose-fitting code must read the physical finger channel when one
exists; compensated motor targets are actuator inputs, not mesh coordinates.
Legacy files without a physical channel retain their original interpretation.
Preserve both channels when exporting a fitted candidate. Re-bake any proposed
motor preload explicitly and require fresh native replay; do not apply it twice.
The hand reward uses physical poses under the user's 2026-12-30 approval, while
motor observation/actions and hand/object reward weights 1/2 remain unchanged.

An explicitly unqualified geometric grasp can initialize the existing fitting
pipeline without inheriting a native grip certificate. Bind the single proposed
physical state, fourteen motor targets, contact roles and source geometry by
checksum. Mark it geometry-only throughout target generation and materialization.
A static constrained-body hold may motivate a hypothesis but cannot qualify it.
The complete original native pickup gate, clearance/continuity evidence and
source-video comparison still apply to the resulting independently fitted motion.

When source and candidate durations differ, use an explicit attributed
source-video-time map to sample the original retargeting. Interpolate positions
and joints and use quaternion interpolation for rotations. Reject absent or
out-of-range mappings; never silently equate frame indices across retimed clips.

Per-step body-state resets do not establish exact within-step kinematic tracking.
Measure this limitation rather than assuming it away. Fixed-root/joint-constraint
experiments are diagnostic-only; preserve their imperfect constraint errors.
The tested static clamps retained objects under joint constraints but complete
motions still failed acquisition/carry. These results do not justify replacing
the original gate or changing production dynamics. Training remains blocked.

Rank complete-motion control proposals using pickup fidelity and the recorded
native contact-depth violations together. Object tracking alone can reward
intersecting grasps. This ranking is an offline search heuristic; neither its
score nor a shallow contact sensor reading replaces dense geometry, support,
continuity and synchronized visual checks. Bind the objective and telemetry
availability in each replay report. Older replays without explicit pre-step
articulation-kinematic synchronization are historical diagnostics, not current
qualification witnesses; command materialization requires a fresh synchronized
replay even when its algebra matches the old trace.

For supported acquisition, keep the desired physical pose separate from the
measured loaded motor offset. Insert a smooth, source-clock-attributed settling
dwell and add the existing damping/stiffness velocity compensation. Apply a
loaded offset at lift-off rather than during unloaded insertion. An unqualified
geometric grip may follow its checksum-bound native report for actuator gains;
that provenance does not grant it retention or pickup approval. Reducing excessive
per-digit preload can produce a new contact hypothesis, but normal-force telemetry
does not measure tangential friction or certify a grasp.

When refining replay controls, preserve separate acquisition and loaded-closure
ramp times. The incumbent must retain its exact command parameters and all of
those timings. Applying its loaded correction during initial acquisition is a
different experiment, even when the digit amplitudes are identical. Seed and
continuation receipts must remain attributable; reconstructing commands alone
does not guarantee repeated contact outcomes.

## Coupled acquisition and release planning

Validate the grasp endpoint independently of fitting convergence. Project its
physical fingers/wrists onto explicit hand/object and hand/self clearance plus
required-pad proximity bounds, while keeping native command bounds and the
attributed motor-minus-physical offset. A changed endpoint is a new unqualified
hypothesis: its donor retention result is not inherited.

Check the entire coupled wrist-translation/finger interpolation. A clear open
preshape and a clear closed grip can still sweep through a rail. Retain a clear
direct edge; otherwise search a bounded configuration space with bidirectional
RRT and densely checked shortcuts. Use positive clearance and native self-contact
exclusions. Time the resulting segments with quintics that stop smoothly at
their checked waypoints; never introduce an unchecked spline. Independently
check the resulting dense path. Reuse its reverse for opening on confirmed
support, then clear the source-grounded withdrawal route. This is hand/object
geometry only; whole-body IK, foot support, full-scene clearance and native
acquisition/transport/release are still required.

Budget withdrawal time from wrist travel, wrist rotation and joint change, not
only finger opening. Preserve a source-video-time map; any bounded stationary
ending extension repeats the observed supported ending explicitly. Do not
compress a long return to neutral into a few frames. Verify both final speed
and acceleration after motor compilation or retiming, because either can change
the physical trajectory. Never inherit the pre-compilation collision audit.

Before a costly full replay, screen new grip targets under native load beside
unchanged positive controls. Preserve physical poses separately from motor
targets. A motor-offset search is offline reference synthesis with the same
position drives and limits; it is not a change to policy actions or inputs.
Retention and geometry must both hold. A static positive result, including a
single clean repetition, remains insufficient for full-motion qualification.

For identical geometry, preserve an actually retained bilateral loaded grasp
before attempting to unfold it into zero-overlap rigid geometry. This path is
eligible only with at least 95% static retention, 98% required-hand contact,
the existing sampled native geometry screen, at most 1 mm selected-pose
hand/object contact, no hand/self intersection, and unchanged native motor
limits. Record source checksums and the raw contact depth explicitly. The
acquisition may retain that measured numerical contact only on the same
observed hand/object geometry pair and contact face (normal dot at least 0.8).
Another rail or the opposite face of a thin wall is rejected; an angular
distance-to-goal cutoff must not artificially disconnect a sliding contact.
This is a nominal loaded-contact convention for
an unqualified diagnostic, not permission to disable colliders, attach props,
change physics, or relax the existing 3 mm native hand-contact gate. All other
geometry and the complete native task/visual gates remain required.

For an identical object, preserve absolute native motor commands and keep the
attributed wrist frames as close as clearance allows. The current identity
projection first bounds wrist translation to 2 mm and rotation to 0.01 radian;
after two failed projections it permits at most 5 mm and 0.05 radian, and only
after that also fails it tests a bounded 20 mm / 0.25 radian new wrist proposal.
The wider proposal needs its own native load screen. It records
each attempted bound and the actual correction, and rejects infeasible results. These are proposal
bounds, not evidence of load retention. Rebasing the old
motor/physical offset onto a changed posture changes the actual tested command.
Keep the measured absolute command directly, including its recorded precision;
do not reconstruct it by subtracting and adding float32 finger coordinates.
Different object geometries still require a new wrist/shape proposal and native
validation. No retention certificate is inherited even for identical geometry,
because the physical initialization or acquisition route has changed.

For same-object transfers, strongly retain the measured finger shape and use
a rigid per-hand translation projection first: keep every physical finger and
motor command bitwise fixed, query the equivalent translated object against
the fixed hand, and test 2/5/20 mm per-axis wrist boxes with positive clearance
and required-pad proximity. Restore those wrist translations with arm IK and
independently recheck hand/object and hand/self geometry. This small search
separates rigid-contact feasibility from a redundant arm/finger optimizer's
local minimum. If translation alone fails, try bounded rigid wrist rotation
with deterministic positive/negative axis starts before changing fingers. Use
the equivalent inverse object pose only for isolated geometry queries; the
independent object reference is unchanged. Restore the actual wrist pose with
arm IK and verify exact geometry again. If it fails, record the attempted gaps, then use
a 0.05-radian local finger trust region through the 2 mm and 5 mm wrist trials.
Only after both fail, allow the unchanged native finger range with a wider
wrist proposal. Wrist/arm limits stay separately bounded. These are optimizer
trust regions, not the embodiment's real joint limits. Millimeter-scale wrist
adjustments should not be traded for nearly a radian of loaded-digit unfolding
merely because their prior weights use incomparable physical units.
Infer and validate new motor preload separately for any changed physical pose.
When inferring that preload, include both the clear physical-pose command and
the attributed donor absolute command as explicit search initializations.
Their difference can exceed a small local offset box. Include the donor in
the proposal bounds rather than implicitly excluding it, retain native target
clamping and every physical parameter, and measure retention/contact again.
The two initializations and their midpoint are hypotheses, not certificates.
When transferring an inferred motor improvement into a full task, subtract
the exact donor command already present there. The search's zero-offset
physical-pose seed is not that donor. Verify packet/state checksums against
the full task's motor provenance, preserve the bounded change, and never add
the whole contact preload twice.

A supported near-miss may initialize a local correction if it demonstrably
completed near-reference unsupported transport with sustained required-hand
contact and a stable support transfer. Keep this input eligibility separate from
the stricter final motion gate. Never fit a dropped object's path, move the
independent object reference toward the rollout, or promote the input near-miss.
After at most three loaded-contact window passes, measure fresh native dynamics
rather than repeatedly extrapolating the same local tracking-error scenario.

For measured loaded-contact predictions, preserve force-bearing compliance:
the local arm repair targets at most 1.5 mm hand/object deflection in its
correlated native-error scenario. The nominal pose still targets positive
clearance. This prediction target has headroom below the existing 3 mm native
hand limit; it does not change the independent pickup, contact, continuity,
unwanted-collision or visual gates. A safe measured contact need not be removed
merely because it is a contact. Protect the observed acquired prefix and motor
commands when testing an arm-only correction, then remeasure native dynamics.

Preserve the attributed load-bearing pad set by default, with source normal
alignment as a soft prior and clearance of every enabled collider. A tested
two-hand subset cleared geometry but failed native retention; proximity on one
pad per hand did not establish a useful load-bearing topology. Alternative pad
subsets remain unqualified hypotheses requiring new force/contact evidence.
Record observed and retained sets explicitly. Neither a contact set nor a
static force approximation is a native retention certificate; the current
conservative point-contact approximation also rejects a known retained donor.
Actual bilateral forces and full free-object acquisition/transport/release
remain necessary independent checks.

Retain the attributed patch location as well as its normal when reshaping a
finger, including same-object transfers. Nearest-surface digit proximity can
switch to a different rail face while satisfying clearance and distance checks.
Use the force-attributed geometric witness as a soft spatial prior, since
unrecorded native contact points are not ground truth; independently enforce
all enabled geometry and test retention again with native dynamics.

Persist failed projection checkpoints with an explicit unaccepted status and
checksums. Diagnose the remaining geometry, bounds and contact topology from
that state before making another proposal; optimizer termination alone neither
establishes feasibility nor proves that the grasp is impossible.

Keep optimizer proximity targets slightly inside the independent contact
screen rather than adding tolerance to that screen. The endpoint projection
uses 2.999 mm required-pad proximity against the unchanged 3 mm check; this
one-micron headroom avoids rejecting a restored endpoint for a picometer-scale
floating-point overshoot. Physical pickup and native collision gates remain
unchanged.

After supported-body fitting, distinguish loaded body obstructions from
unloaded hand withdrawal. Preserve the acquisition/carry prefix exactly while
clearing only the explicitly attributed supported-release interval. Use the
interval-aware optimizer and its bitwise outside-window assertions; supplying
interval metadata to the general whole-clip solver does not restrict that
solver. A failed or incorrectly scoped diagnostic must never supply a promoted
reference.

An observed unloaded return to standing must also match the source semantics.
If wrist-frame IK selects a backward torso/forward-arm null-space branch after
complete hand departure, initialize a smooth waist/arm return toward the
reviewed initial standing joint pose. Keep the complete loaded prefix, root,
legs, physical/motor fingers, object, scene and source clock fixed. Then polish
only the intervening window against full scene geometry, with the neutral
endpoint and prefix locked. This is an unqualified trajectory proposal until
the paired visual, collision/continuity and native pickup gates all pass.

Select diagnostic motor chains from the entire measured task, including
placement and opening. Ranking only unsupported carry can omit the actual
worst release finger. Keep the fixed acquisition prefix, native actuator
limits and unchanged body/object inputs; materialize and replay any selected
command bank result before qualification.


## Require an acquisition witness for the grip itself

A native hold initialized with curled fingers around a rim does not establish
that those fingers can enter from outside. Inspect the actual initial physical
hand state in the hold trace, not only its later retention. A failure to connect
an open approach to a retained endpoint can reflect limited search, inadequate
hand-sized workspace bounds, or an interlocked endpoint; it is not evidence that
all grasps of the object are impossible.

Prefer generating new grip proposals from a clear open hand with native finger
actuation and a recorded insertion/closure trajectory. A supported or isolated
acquisition fixture remains only a hypothesis generator. Preserve its complete
approach, not just the final physical pose, and independently reacquire in the
full scene with the freely simulated object before using it as a pickup witness.

Preserve independent wrist paths during an insertion. Joint interpolation or a
common descent of both hands can sweep a finger through a rim even when the
initial open pose and final held pose are individually clear. First solve the
arm-only wrist targets; if that fails, an isolated proposal may add a documented,
bounded waist adjustment while retaining the strict wrist error checks. Fit the
Cartesian path at native time steps, report joint continuity, and keep the root
fixed when possible. Donor waist/root changes are not task-body corrections.
Measure both the complete acquisition and the loaded hold; a stable final hold
does not excuse earlier penetration. Keep negative preload timestamps in raw
data and explicitly rebase the complete interval only in review copies.

Do not equate clearance with an open hand. A solver initialized near a curled
loaded pose can select another curled branch. Establish an explicitly extended
finger preshape, retain the opposed thumb orientation when appropriate, and
check swept clearance before native closure. Finger limits and allowable
insertion travel come from the selected embodiment, not a clip-specific pose.

Distinguish successful final retention from safe closure and from repeatability.
An isolated matched closed-initialization control can test whether an old grip
still provides a useful seed. If closure drives a finger through an edge, inspect
the exact link/time and test insertion/wrapping order or smaller preload around
an actually observed loaded physical posture. Select that posture only while
all required hands contact the nearby object. A motor-minus-physical offset is
a proposal, not a force measurement or guarantee. Bind the actual applied motor
history; a legacy summary field may describe a different diagnostic baseline.

Bound exterior/upward proposal travel using the actual hand geometry, rather
than assuming a fixed small Cartesian box fits every embodiment. Keep lower
bounds and later full-scene checks so a route cannot quietly pass under a floor-
supported object. Record searched bounds, failed frontiers and uncertainty.

### Reuse an observed acquisition as a proposal, without inheriting its failures

`observed_acquisition_proposal` can export an independently screened, loaded
physical pose together with its preceding OPEN wrist/finger/command history.
The selected loaded pose must satisfy the existing local geometry, native
separation, nearby-object and required-hand contact checks. The whole prefix may
still have failed: retain that failure and its complete metrics explicitly.
This proposal is not the stricter acquired-grip certificate and cannot unlock
training, establish collision-free acquisition, or promote a reference.

Transfer only wrist poses expressed relative to the measured object, physical
finger positions and applied motor history. Require identical object geometry
for this direct path transfer; never copy the donor's elevated root/body/stance.
Fit those targets into the independently grounded task reference with its fixed
scene, object trajectory and source clock. Use a smooth time parameterization
with zero endpoint velocity/acceleration and enough duration for the native hand
rate. Preserve physical poses separately from motor commands, including during
opening. A reversed acquisition is merely a release proposal: support, finger
disengagement and collisions must be checked again.

Compare the resulting full motion with its parent and the source, audit the
complete geometry and continuity, and run a fresh free-object native pickup.
An isolated hold, a selected safe frame, or the transfer itself inherits no
complete-task pass. The ordinary all-six training gate remains unchanged.

### Keep contact measurements distinguishable

PhysX contact-stage separations and post-step geometric overlaps can differ.
Retain both with sample clocks, link/object transforms, collision asset hashes
and exported cooked convex hulls. Analytic primitive controls and independent
geometry checks help attribute discrepancies; a no-hit scene query is not a
clearance measurement. A shadow audit does not change acceptance thresholds.
Do not silently replace a failed contact-stage gate with the more favorable
measurement or describe an unresolved discrepancy as a confirmed SDK bug.

Physical pose bounds are not motor-target clamps. Constrain physical trajectory
variables using the robot's physical joint ranges. Keep the separately recorded
native soft target limits on proposed/exported motor commands. A measured loaded
finger may legally lie beyond a soft target margin because contact deflects it;
forcing that pose into the motor range creates an artificial grasp-lock conflict.
Keep native gains, effort/velocity limits and command clamps unchanged, and
validate both channels during the fresh replay.

If a new acquisition needs longer than the body can spend at the object, do not
pull low wrist targets earlier into an upright, unreachable pose. Add a smooth
stop/dwell/restart at the last geometrically supported pre-lift pose instead.
Retain all spatial paths, resample every time-dependent channel consistently,
update frame-indexed annotations and preserve an explicit source-video time map.
Schedule completion against that supported dwell and the observed object motion,
not a historical proximity annotation that may precede lift by several seconds.
A modeled support test only authorizes a timing proposal; the subsequent replay
must use the ordinary freely simulated object without added support.

Preserve successful motor preload when repairing contact. An implicit-drive
torque estimate is a diagnostic, not an exact inverse controller. A new target
computed from measured physical pose, torque/stiffness and damping can lose a
previously working grasp even if its predicted geometry improves. Prefer
preserving the original command history through the clear prefix and applying
small, attributed physical-pose corrections to that command proposal. Recompute
only explicitly required timing compensation, keep command clamps unchanged,
and reject any candidate that loses the pickup in a fresh native replay.

When a supported body fit stalls, first check that free-space endpoint wrist
priors agree with its frozen endpoint poses. Keep loaded grasp targets intact.
Check signed-distance Jacobians against finite differences at the actual
offending geometry before blaming contact gradients or increasing iterations.
A different QP scaling can improve numerical progress without resolving a
physically incompatible initial stance.

Treat stance selection and trajectory projection as separate stages. After
documented arm/body obstruction, propose a bounded coherent initial placement
and support footprint, with flat planted-foot targets and the independent
scene/object/grasp trajectories fixed. Test several obstacle-directed initial
guesses and an alternative supported leg-posture initialization: repeated
linearized corrections inside one contact topology can remain trapped even
when another posture is feasible. Sampled whole-body feasibility is only an
initializer. Restore both endpoint support poses, interpolate attributed body
samples, restore dense wrist/support targets with native joint/rate bounds,
then run full swept collision and continuity audits. Record the complete root
and support displacement, physical fingers, source clock, parameter bounds and
proposal hashes. Require synchronized parent/candidate visual comparison and a
fresh freely simulated-object pickup replay before promotion. Never inherit
acceptance from a sampled stance solve or an expanded diagnostic pelvis box.

Discover collision pairs again after each sampled stance solve. Clearing only
the original left/right body obstruction can introduce a previously inactive
opposite-leg collision. Add newly observed full-scene contacts to the next
solve, rank basins against the final discovered constraint set, and retain an
independent full-scene query in the sample report. A small residual over a
fixed, incomplete pair list is not a collision-clearance result.

For grip retention, keep commanded and physical finger channels separate all
the way through export. A registered-model pose may contain desired physical
digits; copying its last fourteen coordinates into motor targets can discard
the compensation that maintained load. Preserve source compensated motor
commands through acquisition, hold the attributed acquired motor posture
during rigid object-relative wrist transport, and blend back during source
withdrawal. A measured physical grip can supply the reward target through a
rate-bounded transition, without replacing those motor commands. Require both
the unchanged SDK contact limit and post-step geometric evidence at the anchor,
and require a new complete native replay for the resulting trajectory.

Preserve an existing opening waveform exactly once. Transfer its source
opening/withdrawal residual while fading the difference between the held grip
and the source grip at opening. Blending from the held grip toward each
already-blended source sample would square opening progress and delay release.
Apply the same rule to physical digits, compensated motor targets and
object-relative wrist poses. If held and source opening grips coincide, the
export must reproduce the source opening unchanged. A later body-clearance
initializer must use that exported release rather than blend it again.

An acquisition recording can also contain a long closed settling dwell. Its
literal time reversal delays opening while a source wrist already withdraws.
For a supported release, synthesize bounded physical opening to the existing
verified aperture, promptly remove the measured loaded motor offset, and add
the unchanged native damping/stiffness velocity compensation. Finish opening
at a safe native rate and hold the aperture through the remaining withdrawal;
keep the annotated clock and all body/scene/object samples. Preserve inactive
hands and all acquisition/transport commands. Check the opening sweep and
continuity, then remeasure the complete free-object task. This is a hypothesis
about hand motion, never permission to attach or reposition the object.

Native joint-rate bounds alone do not guarantee a gentle correction onset.
A permitted small joint change over one reference interval can still disturb
a loaded grasp. If a local repair introduces such a transient, construct a
shared smooth onset for body, physical-digit and motor-reference corrections,
including the interpolation segment entering the first edited frame. Record
the separate correction-rate budgets and unchanged prefix. Re-audit the
complete interpolation and repeat the free-object test; smoothing is a new
unqualified proposal and can reintroduce geometry or lose the grasp.

Use the extracted world object path as a fidelity prior, not a guarantee of
physical clearance. If native replay shows an unintended room-contact impulse
during transport, query object/room distances explicitly. A mocap object and
static room can produce an empty MuJoCo contact list despite overlap; use
conservative broad phase and direct signed-distance queries. Add a small,
bounded, smooth position residual when needed, retaining source orientation,
clock, acquisition prefix and endpoint. Derive the carry buffer from measured
tracking error. Fade it toward intentional sustained support, which can begin
before a supported slide or orientation settling finishes. A numerical query
tolerance at an existing resting contact does not change native qualification
limits. Refit the rigid object-relative grasp to the new path, preserve the
separate motor schedule, and repeat dense object/room, robot, continuity,
three-panel visual and native free-object checks. Report the displacement from
the extracted prior and any unchanged-prefix limitations explicitly.

A sampled supported pose is not a continuous supported motion. Feed collision
witness times from a failed full-motion fit back into the stance initializer,
and retain the discovered constraint set. Previously fitted sample postures
can initialize new witness times; source/grasp/support constraints remain
independent. Keep free-space wrist tracking as a pose prior rather than an
unconditional Cartesian lock. Loaded grasp constraints and planted support
remain explicit. Audit interpolation and rates again after restoring dense
targets, because feasible isolated poses can still connect through an obstacle.

Distinguish original grasp-initializer identity from fresh revalidation
identity. A new completed carry must bind its own reference bytes, raw trace
and task-passing audit. Its complete measured error scenario can then guide
clearance; a failed carry supplies only its independently safe acquisition
prefix. Preserve both provenance chains and never substitute an initializer's
old data hash for the new physical evidence.

Separate acquisition timing from loaded-transport timing. Globally slowing a
clip also changes how its grasp settles, so it does not isolate transport
inertia or collision-stage spikes. When testing a slower carry, first bind an
exact task-passing native trace and a prefix with safe hand/nonhand contact
separations. Preserve every acquisition sample bitwise through an attributed,
unsupported, bilateral-contact anchor. Smoothly reduce the subsequent clock
rate while retaining the same spatial paths and explicit source-video clock.
Remap contact/release annotations and invalidate old time-bound scenarios.
Resampling is an unqualified new reference: perform synchronized comparisons,
dense geometry/continuity checks and a fresh zero-control native replay. A
successful slower diagnostic is not evidence for the original-speed motion.

The editable contact window should follow the first measured unsafe contact,
with a small anticipatory margin. Do not take the earlier of that boundary and
grasp acquisition: that reopens a successful approach to unrelated nominal
geometry repairs and can disturb the working grasp before the actual fault.
Keep the measured clear prefix and its original motor samples fixed. Report
immutable nominal-prefix discrepancies separately from actual native-contact
evidence; neither is permission to omit the final full-motion audit.

Isolate acquisition repairs from supported-release repairs. A small arm change
can destroy a working acquisition even when it improves the nominal clearance
report. Revalidate that change before combining it with a new object path or
opening schedule. If a measured acquisition fault is confined to a digit,
first keep the entire body approach fixed and fit only that finger group in a
bounded prefix ending at an independently verified safe loaded-grasp anchor.
Keep the complete post-anchor physical and motor schedules exact, including
the damping-compensation suffix. Derive damping/stiffness from the attributed
native run rather than inferring a new controller law. Such a proposal still
needs a complete new pickup, geometry, continuity and synchronized visual test.

After actual support transfer, arm-only opening projection may keep physical
finger targets and compensated motor commands exact while releasing the
loaded-wrist constraint. Keep the wrist path as a soft video prior and inspect
the resulting withdrawal for extra excursions, reversals and delayed release;
a lower penetration number alone cannot promote the candidate. Compare the
parent and candidate with their own manifest-bound reference overlays. The
same observed grasp is not proof that independently synthesized acquisition
and release edits compose safely.

When reusing a native grasp, compute the measured wrist frame relative to the
measured object at the same instant. Pairing measured fingers with a wrist
frame relative to the independent reference object silently includes the
object's tracking error in the assumed grip. Preserve the exact reference
anchor, then blend the local wrist relation and physical fingers toward the
observed relation at bounded correction speeds. Transport that relation along
the independent object trajectory; do not move the object to its measurement.
Attribute the reference and observed relations separately, and keep the same
blend in later support-window constraints. Recheck the entire correction for
contact continuity, geometry and actual loaded pickup; a safe anchor alone is
not a complete-motion certificate.

### Contact-patch escalation and acquisition controls

Use the complete native approach as well as loaded transport when locating a
grasp defect. A safe loaded frame does not erase a closing impact. If perturbing
a finger in either direction merely exchanges collisions with neighboring
object features, inspect the actual contact state and the parametric geometry.
The local grasp patch may be wrong for the robot's finger dimensions. Do not
spend repeated pose-window iterations preserving a trapped contact topology.

Sample small rigid-hand transforms relative to the object, using a measured
contacting hand pose and all its collision shapes. A virtual opposite object
translation can evaluate relative distances efficiently; it is only a geometry
query, never a change to the reconstructed object or a simulator pose write.
Retain proximity of the measured load-bearing digits while clearing the entire
hand. Fit the selected hand displacement before its first native contact,
preserving hand orientation, the other hand, planted support and source motion
as far as reachable. Escalate from the active arm to strongly regularized waist
and compensating opposite-arm IK only after recording the arm-only failure.
Keep finger commands, independent object trajectory and source-video clock
exact while testing a spatial patch change. This geometry proposal has no
force-closure or physical pickup certificate.

A previous equilibrium drive can fail to acquire the displaced patch. Test
small independent positive and negative offsets to the relevant flexion
coordinates, including antagonistic combinations, through the existing native
actuators. Keep other drives exact, smoothly establish the proposal before
contact, and remove the added bias during supported release. Do not infer the
correct drive direction from a single torque sample: implicit-drive torque,
contact deflection and desired physical posture are different quantities.
Materialize any useful diagnostic command sequence and repeat the complete
task with zero diagnostic controls. Never qualify a motor bank or static hold.

Preserve coordinated finger paths when adjusting acquisition timing. Straight
interpolation between open and closed joint vectors can sweep through an
obstacle even if both endpoints are clear. Timing adjustments must preserve
path ordering, actuator bounds and the later loaded schedule, with complete
continuity and native contact evidence. A lower speed alone is not a safety
certificate; changing one digit's timing can also disturb the rest of a grasp.

During release, use measured contacting geometry to propose a bounded outward
withdrawal, then apply the ordinary arm IK and overlapping clearance windows.
Do not blend back into an object while fingers remain physically hooked.
Reference finger poses can differ substantially from loaded native angles;
where available, require measured whole-hand clearance and loss of native
contact before returning to the unmodified path. Preserve the independent
object reference and verify actual supported placement and stability again.

After an otherwise valid pickup, repair arm/torso self-contact through arm
redundancy with the demonstrated wrist paths constrained, rather than trading
away the grasp. The current implementation uses 0.1 mm nominal wrist-position
and 0.001 rad orientation tolerances. Hand/object contacts immutable at that
hierarchy level remain in the independent audit and cannot be waived. All of
these candidates remain unpromoted until the original complete-task native,
collision, continuity, contact and synchronized visual gates pass.

### Between-frame arm branches and loaded contact

Audit the interpolated robot, not only wrist agreement at video frames. A
redundant arm can match consecutive wrist targets while rapidly switching
joint configurations. Joint interpolation can then move the wrist away from
the intended path between those frames, perturbing a coupled bimanual grasp.
Report joint speed/acceleration and dense wrist position/orientation error at
the times of measured native contact faults. A time coincidence is a causal
hypothesis to test by replay, not a diagnosis established by images alone.

Before moving an otherwise useful grasp, test a smoother redundant arm path
with the same wrist targets. The current branch-smoothing proposal uses a
120 ms filtered initializer and forward/backward bounded IK projections, with
the root, legs, waist, physical fingers, drives, object, scene and clock fixed.
Normally preserve acquisition through the retained grasp anchor; if native
faults precede it, extend the edit window only far enough to include the
offending acquisition interval and attribute the changed prefix explicitly.
Check both immutable temporal boundaries. Record frame-level IK accuracy,
dense wrist error, collisions and continuity for parent and candidate. This
does not repair an intrinsically discontinuous wrist target, certify balance,
or substitute for a new full-task native replay.

Pure hand translations, rotations about a measured contact pivot and auxiliary
digit recruitment are separate unqualified grasp proposals. A contact pivot
defines an offline rigid-transform parameterization, never an object weld.
If recruiting another digit, use measured geometry to choose its coordinate
and closing direction, acquire it while the object is supported, then relieve
the original digit after acquisition. These geometric and local-gradient
forecasts do not establish load sharing; verify measured forces and all
original pickup gates, materialize useful drive traces and replay them again.

### Matched physical slots for causal refinement comparisons

Do not infer a late correction's effect from a different simulation slot's
failed initial grasp. Even identical references can yield different contact
outcomes across environment positions or resets. For a controlled comparison,
retain the complete physical scene layout, vary one attributed actor's motor
reference between full resets, and bracket alternatives with its source
controls. Keep other actors' reference controls fixed. Raw-output filtering may
save only the selected actor after simulation; it must not remove physical
contexts or change collision groups. Bind each round's reference-bank hashes
separately for later materialization. Compare commanded and physical prefixes
before the first intervention, and report repeated-control divergence. Matching
a slot reduces one confound but does not prove deterministic replay, robust
grasping or a causal improvement when the pre-intervention states diverge.
If resets retain history-dependent contact outcomes, use one fresh simulator
process per alternative and a fresh baseline on the same physical GPU, keeping
the actor slot and full layout fixed. Compare the unchanged physical/command
prefix again; a fresh process is a control technique, not a substitute for
measuring comparability or for the final materialized zero-control validation.

### Conditioning redundant body motion before changing the grasp

When arm-only projection cannot retain both wrist frames smoothly, allow a
small, strongly regularized waist correction before changing the grasp patch
or moving the robot's stance. The current proposal bounds each waist coordinate
to 0.04 radians from its source and arm coordinates to 0.5 radians, while keeping
the root, legs, physical fingers, motor targets, object, scene and source clock
fixed. Preserve wrist targets at the original timestamps and measure their
interpolated paths separately; accurate frame endpoints alone are insufficient.

Test the lowest level in this hierarchy first. A substantial reduction in dense
wrist error without worse source acceleration is a reason to run physical
validation, not to keep escalating the search or to declare feasibility. These
proposal stopping criteria do not change the native contact, collision, full
pickup, placement, continuity or visual-review gates.

Only after documented arm-level failures consider a bounded, coherent horizontal
stance translation. Move the whole robot consistently, retain root height and
orientation and the leg configuration, and keep the scene and object fixed.
Restore task wrist targets before measured hand contact; preserve both support
and source-camera evidence. Reject unreachable or colliding translations. A
zero-translation solution remains preferable when it supplies the required
conditioning. Record the hierarchy level, coordinate bounds, displacement and
immutable channels in the candidate's provenance, and validate every exported
candidate with a fresh complete native replay and paired visual comparisons.

### Attribute the first contact fault and validate the return

Inspect the earliest violating digit and its first temporal contact cluster,
as well as the largest later error. A later maximum can distract from a failed
acquisition. Keep a repaired short interval separate from a qualified full
pickup: report all subsequent faults, contact continuity and object transport.
Use fresh matched-slot controls to distinguish a correction from a different
initial grasp, and disclose when the physical GPU or prefix differs.

A short wrist-clearance pulse can remove one intersection but reintroduce it
when the hand returns during ongoing finger closure. If this occurs, reject the
pulse rather than counting its short safe window as progress toward acceptance.
Propose the smallest nearby clear patch before contact and retain it until a
measured whole-hand-clear return point. A source trace supplies a hypothesis for
that return, not a certificate for the changed grasp. Keep independent object
evidence, scene, native physics and finger commands fixed while testing the
spatial change; repeat the complete physical and visual checks afterward.

### Preserve foot support rather than unnecessarily freezing leg coordinates

Distinguish a failed arm/waist workspace from a poorly recovered hand target.
Inspect the actual saturated joint bounds and wrist errors. If documented arm,
waist and small coherent stance attempts cannot fit an otherwise useful grasp,
a supported whole-body IK proposal may permit a small pelvis-height change and
compensating hip/knee/ankle motion. Constrain both original foot frames in space
instead of using identical leg angles as a proxy for planted feet. Preserve root
orientation, the independent scene/object and video clock, and the finger
physical and motor channels. Increase deviation penalties toward torso and legs.

The current experimental fallback permits 10 mm per horizontal pelvis coordinate
and 15 mm pelvis-height deviation, with compensating legs and fixed foot frames.
It permits 0.06
radian leg changes, 0.04 radian waist changes and 0.3 radian arm changes. It uses
forward/backward temporal projection and fixed temporal boundaries, with a
finite-difference check of registered foot/wrist Jacobians before fitting. These
are proposal bounds, not evidence of dynamic balance. Report pelvis displacement,
foot-frame error, dense support/slip and collision/continuity deltas for the full
trajectory, followed by the same paired visual and native pickup checks. Do not
promote a merely reachable pose or silently inherit a prior grasp certificate.

### Signed-load hypotheses and measured contact-driven motor synthesis

For an alternative hook topology, use a contact-point Jacobian and the proposed
object support wrench to estimate signed joint torques. A uniform closing bias
is not equivalent to load compensation. Check virtual work numerically at high
precision, preserve an exact measured-grasp positive control, and test native
retention before spending effort fitting a whole-body approach. These torque
estimates do not establish force closure. In the current crate test all seven
signed-load hook proposals failed stationary retention while both unchanged
controls held; none may be transferred to a training reference.

An alternative offline synthesis experiment keeps body commands and independent
object evidence exact and observes native SDK finger contact depth. When a
finger link exceeds 1.5 mm depth, estimate that link's geometric clearance
gradient with respect to its finger joints at the actual measured state. Apply
a small minimum-norm integral motor-target correction, limited to 0.12 radians
and 0.6 radians/second. Preserve the acquired compensation through release, then
decay it smoothly. All other robot channels, physics and scene geometry remain
unchanged. Degenerate gradients produce no speculative direction change.

This feedback is a reference-synthesis oracle, never a trained action law or a
qualifying manipulation witness. Record its exact native motor targets and
physical fingers separately. Freeze a useful trace, audit its resampling and
continuity, render synchronized parent/candidate comparisons, and repeat the
entire task without feedback before applying the unchanged qualification gate.
Use fresh processes on the same physical GPU and attributed actor slot; retain
all other scene contexts and measure unchanged-prefix comparability. The gate
explicitly rejects feedback-enabled probe receipts.

The first full-task contact-driven experiment failed the mechanical gate for
both crates. Its unchanged physical and object prefixes matched the source
exactly up to intervention. Clip05 lost its crate; clip06 completed unsupported
carry and placement but increased penetration. An earlier interpretation of its
low height-based contact fraction was incorrect because that interval included
supported release. Preserve the negative result and the corrected task evidence.
Neither proximity alone nor a local clearance improvement qualifies a grasp.

Keep validation-servo diagnostics separate from motion refinement. The ordinary
prescribed-body witness writes body velocity into state, but its implicit drives
retain zero velocity targets. A separate diagnostic can set those drive targets
to the same prescribed velocities to investigate within-step braking. It must
retain all native gains, finger drives, scene collisions and free-object physics,
and disclose the difference. Its receipt is explicitly ineligible for the
existing training gate; it does not silently change the qualification protocol.

When testing pace, distinguish slowing only loaded transport from slowing the
complete approach and closing interval. Resample body, physical fingers and the
independent object path together, remap all contact/release annotations, and
retain the explicit source-video clock. The first half-pace tests retaining
literal motor paths failed both crates and are preserved as negative controls.

A separate retiming proposal adjusts position motor targets for changed damping
at the new desired physical velocity. Estimate that velocity from the current
physical channel, not an auxiliary feedforward cache that may predate later
pose edits. The correction preserves the linear PD model's nominal load torque
without changing gains or control interfaces. Check that algebra independently,
report command-speed changes, then validate the actual implicit dynamics,
saturation, contact, continuity and source fidelity. Nominal load preservation
is a proposal model, not a measured force or grasp certificate.

### Separate unsupported carry from supported placement and release

An object can remain far above its starting floor after it has been placed on
a table. A height threshold is therefore not an appropriate contact-required
interval. Keep historical height-based metrics explicitly labelled as such;
do not infer failed bilateral carry merely from their low contact fraction.

Use the independent reference's floor/table support geometry to identify
unsupported transport. Measure actual hand contact and actual unsupported load
using native object contacts in that interval, then check the intended supported
or held endpoint and observed-pose terminal stability. The corrected quick
screen and proposal ranking use these existing full-audit task criteria. They
do not change collision thresholds, physics, policy inputs/actions or rewards.
New quick summaries retain the old height-screen value for attribution. Re-screen
old traces into separate hash-bound receipts instead of rewriting their reports.
The new summary was numerically identical to both independently completed full
task audits used for parity validation. Dense collision and visual checks are
still independently required.

For a closing impact, test timing along the existing coordinated digit curve
before replacing its shape with new joint coordinates. A bounded monotone C2
local clock can advance or delay just the offending digit's motor path, keeping
all other digits, body, object and global source clock unchanged. Return to the
original command schedule before the retained-grasp anchor. The current small
bank tests half-frame through four-frame advances/delays with one-to-two-second
shoulders, preserving its source control in the original actor slot. These are
offline actuator-timing proposals, not changes to a policy's action law. Assess
the whole closing/return interval and all later contacts; freeze useful commands
and validate a fresh full task before promotion.
