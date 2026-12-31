# Video-conditioned motion pipeline

For the reviewed December 2026 G1 clips, start with the
[six-clip reconstruction handoff](RECONSTRUCTION_HANDOFF.md).
It records the original scene and motion inputs, selected trials, paired
exports, integrity checks and remaining work before physics tracking.

The [physical grasp extraction/refinement method](GRASP_EXTRACTION_REFINEMENT.md)
records the current task-agnostic approach, separate physical/motor channels,
independent native pickup prerequisite and known crate limitations.

## Residual tracker preparation

The [six-motion tracker proposal](TRACKER_TRAINING_PROPOSAL.md) records the
policy, hand control, scene integration, rewards and PPO recipe for review.
Its new bilateral policy interface requires experimental approval under
the workspace agreement. Training has not started.

Prepare the explicit body, finger and object arrays from the selected
reconstruction stages with the following command.

```sh
python -m cluster.motion_pipeline.prepare_tracker capture_run tracker_references
```

This verifies the source stage digests, joint mapping and clock. It exports
29 body and 14 finger joint positions by name, plus room-world root/object
poses and timestamps. The manifest preserves provenance and per-clip scene
inputs. This bundle needs the reconstruction simulator loader described in
the proposal. It cannot be passed to the legacy pick PKL loader directly.

## Unified G1 refinement

From the repository root, supply one version 2 capture and a fresh output
directory. Use the same headless environment as in the handoff. This stage
starts at the calibrated capture boundary. It needs no selected IK seeds,
grasp trials, previous robot references or clip-specific overrides.

```sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES=-1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python -m cluster.motion_pipeline.run cluster/motion_pipeline/specs/clip03_kinematic.json results/clip03 --stage combined
```

The same command accepts the other five capture specifications. Each output
contains the grounded and hierarchical trajectories in `ik/`, a first
`grasp/`, an optional `retry/`, the normal pass in `final/` and the
selection record in `pipeline.json`. A prior standalone `--stage refine`
in the output's `ik/` is reusable after checking completion, capture paths,
SHA-256 digests and the frozen object arrays. Use a new output root if a
combined trial already exists. All trajectories remain candidates.

The runner checks initial object clearance against the tabletop over five
frames. A supported single-hand bottle uses the reach search and tests the
elevated approach. Other objects start with centered grips. Run the normal
pass, then compare its whole trajectory with its grasp parent. Require
sampled clearance and joint limits first. Rank the number of frames passing
both digit and static support checks, digit pairs, static support, hand
proximity, lower drift and lower jerk in that order. Keep the earlier result
on a tie.

If the better trajectory still misses proximity, digit contact or static
support, documented arm-only residual above 2 mm permits one retry from IK.
Use centered for table pickups and balanced otherwise, then run its normal
pass too. A single-hand placement shift additionally requires residual above
2 mm after the torso solve. A two-hand shift uses late grasp failures and
residual above 1 cm. Existing shift bounds, fixed scene/object checks and
foot-support checks still apply. Select the best complete trajectory among
these at most four candidates. Read `pipeline.json → result` for the chosen
folder. The folder named `final` contains the first normal proposal and may
be rejected. All trials and their comparisons remain available.

This selection rule prioritizes supported contact. Other metrics can still
trade off when that count improves. Visual and dynamic checks remain separate.
See the [six-clip regression study](REGRESSION_STUDY.md) for the diagnosis,
paired results and remaining limitations.

To compare locally, copy each complete clip folder and its stage reports.
The following command reads the original review manifest and produces
`index.html` with embedded videos plus `comparison.json`. It checks capture
identity, file hashes, frame alignment and object equality before comparison.

```sh
D="../out/demo_vid/world_motion_20261222"
python -B cluster/motion_pipeline/paired_review.py "$D/normal_review/comparison.json" "$D/combined_20261224_a" "$D/combined_review"
```

## Default G1 refinement from December 23, 2026

Start with Pi3X-initialized JOSH, Holosoma with DreamControl hands and the
independently calibrated world object track. Version 2 of the runner consumes
those exports directly. No previous IK output or seed directory is needed.
Copy [the capture example](specs/clip03_kinematic.json) and replace each
input path with the corresponding capture file. Paths can be relative to
the specification. The scene directory contains `scene.xml`, its assets and
`collision_scene_receipt.json`. Use the matching replay transform, registered
camera audit and per-frame association receipt for that capture.

From the repository root in the approved reconstruction environment, use a
fresh output directory for each stage.

```sh
python -m cluster.motion_pipeline.run capture.json results/preflight --stage preflight
python -m cluster.motion_pipeline.run capture.json results/check --stage verify
python -m cluster.motion_pipeline.run capture.json results/candidate --stage refine
```

Preflight checks timing, joint mapping and camera agreement. Verify runs the
numerical pass and saves diagnostics only. Refine also saves synchronized
grounded and refined NPZ files, three-panel videos and matching frame sheets.
The geometry views show collision proxies. They do not show the textured room.
Every result starts unaccepted. Inspect `arm_trial.json`, `repair.json`,
`source_view.json`, `report.json` and both videos before promoting a motion.
Keep the full task and visual checks in the repository reconstruction contract.

The current recipe supports 30 Hz, fixed-orientation objects with one active
right hand for the bottle or both hands for the crate. The object position
can move. A changing orientation requires rotating the reach targets too.
The solver uses 64-frame windows, 20-frame overlap and 18 frames of padding.
It tries arm motion with the root fixed before allowing a common XY translation
for unresolved non-arm obstructions. It penalizes deviations progressively
from hand through waist and legs, then checks interpolated poses at 240 Hz.
Report the frames where an object moving faster than 5 cm/s is more than
10 mm from **any required** hand or wrist. This proxy does not measure grip
forces or establish physical executability. No simulator time steps or
policy calls are part of these stages.

## Experimental DreamControl grasp refinement

The historical `source_view/clip01.json` in the example below is a separate
audit produced by [source_view.py](source_view.py) from two saved stages.
Current v2 `refine` exports include a compatible `source_view.json` with
hashes. The numerical-only `verify` stage does not export trajectories.
See the [input requirements](RECONSTRUCTION_HANDOFF.md#replaying-the-last-stages-from-existing-evidence)
before using the grasp CLI with a new capture.

Use an audited hierarchical motion as the parent. The source-view audit
identifies the parent, registered camera and geometry by path and digest.
The grasp stage uses a precomputed world track with fixed object orientation.
It never attaches the object to the wrist. The input bottle must have the
expected frustum or cylinder collision model. Crates use the two upper rails.
The robot wrist and digits are initialized from the object geometry. JOSH
remains a whole-body reference and its wrist reprojection error is diagnostic.

Run in the reconstruction environment with the repo root on the Python path.
Each command expects a fresh destination. Substitute the paths for your clip.

```sh
python -m cluster.motion_pipeline.grasp source_view/clip01.json calibration/clip01/association.json clip01.mov reach/clip01
python -m cluster.motion_pipeline.grasp source_view/clip01.json calibration/clip01/association.json clip01.mov centered/clip01 --grip centered
python -m cluster.motion_pipeline.grasp_review review centered/clip01 reach/clip02
```

The optional `--probe` stops after the isolated grip search. For a fully
recorded failed reach, `--retry-from reach/clip01` checks the source hashes,
arm-only residual and missed frames before allowing a fixed XY adjustment for
a bottle or a wrist-preserving solution for crate rails. The `--grip balanced`
variant tests intermediate wrist tilt on low bottles. For a documented late
crate miss with residual above 1 cm, it can translate the robot up to 11 cm
toward placement. The report records the shift and support-height corrections.
A retry starts from
the same hierarchical parent. It does not inherit the failed pose sequence.

The solver first adjusts the arms, then the waist. A residual over 2 mm
after the waist stage enables a pelvis pivot about the shared hip axis
with compensating hip angles. The residual combines position and scaled
angular error. Recheck both ankle frames, joint limits, jerk and 240 Hz
penetrations. The grip interval is inferred from object speed. It can miss
early touches, delayed lift or release. The 2 mm check requires a thumb
and an index or middle finger on **each** required hand. The static check
uses submillimeter digit gaps, approximate normals and a friction pyramid
with coefficient at most 0.5 and 50 N normal budget per hand. It is an
optimistic diagnostic for the modeled mass and center of mass. Neither
metric establishes a load-bearing grasp, balance or dynamic feasibility.

Copy completed directories to the same local drive before generating the
offline page. It checks the videos with ffprobe and uses relative paths.
Keep the videos, arrays, review directory and JSON files together.

### Contact normals and tabletop route comparison

Start with a completed grasp folder in the original workspace. Use a new
output directory. Each parent contains the previous articulated grasp,
including its earlier placement and finger corrections.

```sh
python -m cluster.motion_pipeline.contact_normals reach/clip02 normals/clip02 --over-edge
python -m cluster.motion_pipeline.contact_normals reach/clip03 normals/clip03
python -m cluster.motion_pipeline.grasp_review normal_review normals/clip02 normals/clip03
```

The normal pass freezes the root, legs, waist, scene, object track and hold
interval. For each task hand it chooses the closest primitive per finger
and recomputes witness points and inward normals at each iterate. The loss
aligns the thumb normal with the opposing fingers, penalizes gaps and
balances estimated forces and moments around the modeled center of mass.
The inner nonnegative least-squares solve uses reduced friction. It freezes
load coefficients during each linearization. The outer banded solve couples
neighboring arm and finger poses. On low bottle pickups a height residual
discourages offset contact forces. On crate rails changes are concentrated
around frames that fail the prior static screen. Subframe clearance checks
can back off a change or return the parent.

Use `--over-edge` only for a single-hand tabletop approach. It compares
shoulder and elbow arcs into the open hand, repairs collisions, and requires
a shorter wrist path relative to the object with no higher peak speed.
The original parent remains available for comparison. The route search and
normal objective are separate. The approach ends before the measured lift.

`normals.json` stores contact points relative to the center of mass in scene
axes, normals and signed gaps in meters. The reported angle is between the
thumb normal and the negative mean direction of the two opposing fingers.
The summary uses the larger error across hands on each measurable frame.
Coverage requires three measurable digit contacts per task hand within 9 mm.
Keep the original independent static check and review all frames, including
approach and release. Smaller angles alone cannot establish load support.

## Earlier version 1 experiments

User approval: December 16, 2026. One specification, runner and report format
replace clip-specific optimizer variants. Scene visuals and source artifacts stay
immutable. All six clips remain in scope; clips03/05 are initial integration cases.

## Initial retargeting decision — December 17, 2026

The user selected Holosoma for initial retargeting. Future comparisons start
from original extracted human motion and use Holosoma's interaction-mesh
retargeter, not `retarget_demo_g1.py` or accumulated v8–v12 robot corrections.
`prepare_holosoma` converts original GVHMR SMPL24 body joints to the documented
22-joint, Z-up Holosoma SMPL-X input without smoothing, grounding, or scaling.
It requires explicit human-height provenance and preserves all timestamps.
This converter does not claim an end-to-end retargeting result.

Freeze one Holosoma body recipe across extractors for the blind comparison.
Keep body extraction and body retargeting comparisons separate. The body's
29-DoF G1 mapping does not infer DreamControl finger motion. Fingers, moving
objects, full room collision integration and AnyTO refinement are subsequent
stages with separate receipts. Record and invert Holosoma's floor normalization
and scale before placing outputs into the fixed reconstructed room. Do not
rescale the scene or hide method-specific corrections in the comparison.
See `MOTION_EXTRACTION_COMPARISON.md` for the agreed direction and review plan.

## Stages and honest status

Implemented first: model preflight and AnyTO whole-trajectory geometric refinement.
`numerical_solve`, `trajectory_validated`, `executable` and `accepted` are separate.
The geometric refiner cannot set any of these to true. The coupled AnyTO
MotionSpec compiler, dense robot-image evidence, finger/object force cones,
asymmetric effort bounds and native collision constraints are now integrated in
`solve_contact_motion`. They have only been exercised on clip05's one-second
carry interval, not a complete source task. Controller validation remains absent.
No complete trajectory has been accepted.

The static contact seed passed native separation and equilibrium checks. Moving
trial03 still failed: maximum dense penetration77.15mm, all121 collision samples
failed, and source crate box IoU fell from0.782 to0.377. Full-clip boundary jumps
remain explicit failures; splicing a segment into the rejected parent is only a
review artifact, never an executable output. `motion_refinement` retains native
collision pairs and adds audited omitted-vertex cuts while reusing a rejected
iterate numerically; it never replaces the video/reference targets with that
iterate. `constraint_diagnostics` can inspect saved residuals without optimizing.

`audit_object_evidence` measures projected object bounds against the existing
forward/backward optical-flow tracks. `object_image_goal` adds the corresponding
dense confidence-weighted objective when an `object_tracking` evidence path is
declared. Its symbolic projection/gradient audit passed31 frames, but this does
not establish better motion. Boxes do not measure orientation or depth and must
not be described as segmentation masks. Source/alternate-camera videos and
independent physical audits remain required.

`contact_evidence` now audits every original frame, extracts native exterior
finger/object points in both bodies' coordinates and records actual finite-room
support contacts. The crate source has14/285 frames with verified near grasp
contacts,0 passing the static gravity-support diagnostic and0 with simultaneous
native contacts for both feet. This does not prove task infeasibility. It rejects
silently treating inherited wrist/ankle pins as physically valid contacts.
`actuator_bounds` intersects AnyTO knot and midpoint effort bounds with the
native asymmetric actuator intervals, without modifying vendored source or
loosening its existing motor margins. It is ready for the coupled compiler;
it has not yet been exercised in a solved full-trajectory NLP.

`contact_hypothesis` reconstructs finite support surfaces, exact sole support
triangles, and a previously verified isolated grasp on current geometry. Its
surface patches remain on native object hull faces. `coupled_contact_seed` uses
AnyTO's block NLP and exact rigid-body inverse dynamics to solve both bodies'
static equilibrium, unilateral friction, hand-force caps, asymmetric actuator
bounds and source-image landmarks. This is an initialization diagnostic, not
the full MotionSpec trajectory solve. Fixed contact-point trials failed; allowing
5mm tangential contact regions converged in180 iterations with residuals below
the specified constraints, but native geometry still penetrated by22.6mm.

`native_separation` adds hard separation constraints for active unchanged native
convex colliders using nonzero separating axes in a verified hemisphere. It supports native mesh,
box, sphere, capsule and cylinder support functions and rejects unsupported
types. All native collision masks and exclusions are retained. The first
clearance trial includes 57 active pairs from 11,648 native candidate pairs. The
original mocap seed audit omitted object/static-room pairs; the corrected audit
uses the validated free-object model and preserves all native exclusions. New
active pairs must still be independently audited; active-pair optimization is
not a global collision certificate. No contact-seed state is an accepted motion.

The exact 43-joint DreamControl-hand rigid-body tree is now exported by
`compile_embodiment`. Its58 body frames and center of mass matched MuJoCo over
all285 clip05 frames. `audit_dynamics_model` additionally cross-checks mass
matrices and inverse dynamics at seven deterministic nonzero-velocity poses,
including the registered room coordinate transform. These checks validate the
representation; they do not establish a feasible trajectory or contact model.

`recover_reference` prepares a coherent root/shared-body-joint initialization
from a timestamp- and camera-matched ancestor. Extra hand joints remain intact.
The root-only transplant was visually rejected. The coherent body candidate also
fails collision/contact acceptance, so neither is an accepted motion baseline.
Original inputs and all rejected candidates remain immutable and attributable.

Next work is a feasible full-clip MotionSpec with registered gravity, explicit
stance and finger/object contact forces, preserved asymmetric torque bounds,
dense video evidence, and clearance at interior samples. Contact intervals must come from
the footage; keep the fitting objective uniform rather than adding task-phase
posture templates. Avoid treating a wrist attachment as a valid grasp. The
remaining object-path discontinuity must be a solver variable or an independently
reviewed repair, never frozen silently into a supposedly feasible solution.

The upstream G1 is not substituted for our DreamControl-hand embodiment. The
adapter promotes the moving mocap object to a locked free joint in an isolated
optimization model. Every frame's geometry/body transforms, masses and inertias
must match before refinement. Source XML remains unchanged. No alternate scene,
camera, scaling, symmetry reduction or contact-pair exclusions may conceal errors.

## Execution

After a manual aggregate account allocation review, from the repository root:

```
python -m cluster.motion_pipeline.run cluster/motion_pipeline/specs/clip03.json OUTPUT --stage preflight
python -m cluster.motion_pipeline.run cluster/motion_pipeline/specs/clip03.json OUTPUT --stage refine
```

Use the approved remote `demo_gvhmr` environment, BLAS/OMP one thread and reviewed
CPU affinity. No compute on the Windows workstation. CasADi 3.7.2 was added to that
environment; the engine is vendored with SHA-256 provenance in `contrib/anymotion`.
The upstream setup environment is not adopted. Local edit/push/remote pull applies.

Each new output directory holds resolved specification, immutable-input hashes,
process receipt, bounded worker log, report and terminal receipt. A failed native
query or timeout is a failure report, never an implicit restart. Three attempts
per specification name and stage in a study directory trigger a review hold.

## Agent adjustment interface

Current geometric stage exposes named editable joint families and evidenced
initial/contact anchors. Root and object paths remain locked for the first
comparison. Nonzero root relocation fails explicitly until supported by a
separate placement candidate. Unimplemented controls must fail, not be ignored.

`collision_priority_scale` is the one controlled numerical variable in the first
optimization loop. Default1 preserves the initial recipe;250 multiplies the
summed collision penalty without changing anchors or acceptance tolerances.
This is a soft penalty, not a hard clearance constraint. Both tested revisions
start from the original motion, never from a rejected candidate. Increasing this
scale does not guarantee lower worst-case penetration or better continuity.
`audit_saved` attributes anchor residuals to body/frame without rerunning a solve.

Planned shared dynamics compiler controls: evidenced root-placement region,
grasp region/orientation range, approach corridor, contact-time uncertainty,
reference-deviation allowances and initial-guess choice. Derive contact intervals
from footage; do not impose a generic posture template or blanket symmetry.

Fixed policy includes collision coverage, numerical tolerances, bounded runtime
and required source/support/grasp/dynamics/playback review. Agents diagnose the
dominant failed gate, change one parameter family, and rerun the same runner.
Repeated non-improvement requires revisiting evidence/model assumptions, not
loosening collision tolerance or producing another custom script.

## Review

Geometric fitting uses source-trajectory tracking, temporal coupling and weighted
point anchors. Anchors are soft objectives, not hard guarantees. The same contact
hypothesis must be independently checked. Dense interpolation is sampled at at
least120Hz; this is not continuous-time collision certification. Failed candidates
remain attributable and cannot become accepted parents silently.

Required before promotion: synchronized full parent/candidate videos with source
and alternate views; collision, foot/object support, grasp, motion continuity,
source fidelity and dynamics results. Require controller playback before claiming
execution. HTML should distinguish pending evidence from passed evidence.

### Separation initialization audit

`audit_separation` compares symbolic convex support to MuJoCo world geometry and
native narrow-phase distances before another optimization. Witness endpoint
orientation is not assumed: both axis signs are evaluated against actual support.
At the clip05 static seed, 57 near pairs agree with native distances within
1.8e-9 m after this correction; geometry transforms agree within floating precision.
This is a model/initialization check, not a feasible motion or global certificate.
The earlier three clearance integration trials were reviewed: missing object/static
coverage, monolithic compilation, and reversed witness axes were corrected before
trial04. No acceptance tolerances, geometry, torque limits or task semantics changed.

Trial04 (full vertex epigraph) crashed before saving a numerical state; the exact
underlying native fault is unknown. Its IPOPT model had 49,049 constraints. Trial05
uses exact maximum-support envelopes, preserving the feasible set but introducing
nonsmooth face switches. It has 404 constraints and completed 1,500 iterations in
56.6 s, without convergence. Independent native penetration fell from22.5969mm to
2.2221mm, but contact, support, equilibrium and axis constraints still fail. Neither
state is an accepted pose. Trial06 refreshes native active pairs using trial05 only
as an explicitly rejected numerical initialization; original reference costs and
physical limits remain fixed. No trajectory has been generated by these trials.

### Current bounded smooth-contact loop

Large native distance cutoffs produced false zero distances on separated floor
pairs in this environment. Queries now stay bounded at20mm; retained distant
pairs require a geometrically verified separator. `audit_distance_queries` preserves
this evidence. `audit_grasp_template` separately shows that the old template has
no actual loaded hand/object contacts (its earlier gravity test used near contacts).
Do not infer impossibility from failed local solves.

The robot may now translate both foot-support targets coherently by at most20cm
per horizontal axis, with every support point inside its unchanged finite support
polygon. This implements the authorized initial placement adjustment. Native
contact-face bounds replace the arbitrary5mm patch for newly built hypotheses;
old hypotheses retain their recorded bounds for reproducibility.

Nonsmooth maximum-support solves stalled. The current smooth cutting-plane NLP
starts with a small set of vertex inequalities, preserving all accumulated cuts.
Every omitted vertex is audited at the returned state; the worst violations are
added for the next bounded solve. This is explicitly a relaxation until both the
full-envelope and independent full-native collision checks pass. `Solve_Succeeded`
alone does not establish clearance. The first relaxed problem converged in127
iterations /5.2s but failed full geometry (46.95mm penetration); it is not accepted.
No static diagnostic is an accepted pose or a full MotionSpec trajectory.
