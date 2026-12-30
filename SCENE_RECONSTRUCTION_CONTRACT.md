# Video-grounded parametric scene reconstruction: agent brief and contract

Use this document as the working instructions for an agent reconstructing a
scene from supplied videos. It is independent of a particular motion extractor,
reconstruction model, machine, or dataset directory. Follow the receiving
workspace's access, resource, review, and data-retention rules.

## Objective

Reconstruct the entire environment as editable parametric assets, preserving
visible geometry, object silhouettes, relative placement, textures, and material
appearance as closely as the evidence permits. Aim for near-pixel correspondence
from the source camera and plausible appearance from novel viewpoints. The
intended use is simulation and visual transfer; neither image similarity nor
completion of this workflow establishes successful sim-to-real transfer.

Include background and peripheral objects, not just the interaction area.
Extend off-screen and occluded geometry using physically and semantically
plausible hypotheses. Label inferred portions explicitly. Do not omit missing
information silently or describe fabricated details as recovered measurements.

## Inputs and path resolution

Resolve these inputs from the user's request or the receiving workspace before
starting. Record their actual paths in the run manifest; the names below are
logical roles, not hardcoded directories or required environment variables.

- **Source videos:** the provided files, their clip identities, frame rates,
  dimensions, and timestamps.
- **Output directory:** the user's requested destination, or a new identifiable
  run directory under the workspace's normal results location. Never overwrite
  source videos or an accepted reconstruction.
- **Existing evidence, if available:** calibration, masks, depth/point clouds,
  prior scene parameters, asset/material libraries, and previous review reports.
- **Motion/embodiment, if in scope:** the supplied human/object trajectories,
  target robot description and hands, limits, scale, and coordinate conventions.
  Do not assume a particular robot or start a new motion-extraction study for a
  scene-only request.

Inspect available evidence first. Ask only for essential inputs that cannot be
resolved. If metric scale or camera calibration is unknown, document the chosen
hypothesis and uncertainty instead of claiming a measured scale.

## Execution workflow

1. Inspect every clip and representative frames across time. Inventory visible
   objects, supports, occlusions, interaction areas, and background coverage.
   Determine which clips share a scene and which require different layouts.
2. Establish camera, coordinate, floor, and scale conventions. Build an initial
   semantic layout with conservative category dimensions and support relations.
3. Fit editable assemblies to silhouettes and multi-frame evidence. Use learned
   reconstruction proposals when useful, but preserve provenance and uncertainty.
4. Fit surface-bound materials and lighting, then inspect source and alternate
   views. Complete unseen geometry with explicit, plausible hypotheses.
5. Render and quantify the candidate using the checks below. Rank remaining
   failures by scene coverage, silhouette/placement error, material mismatch,
   physical incoherence, and, when relevant, interaction/collision error.
6. Make attributable revisions addressing those failures, preserve each parent,
   and compare before/after evidence. Keep scene and motion edits separate.
   Continue until the requested criteria are met or report a concrete blocker;
   do not call a render finished merely because it looks recognizable.

## Required deliverables

Place these together under the resolved output directory and provide accessible
links according to the receiving workspace's result-viewing rules:

- Editable scene parameters and a reproducible build/render entry point;
  parameterized assets, materials, textures, cameras, lights, units, and transforms.
- An asset inventory with semantic assembly/connectivity, source evidence,
  observed/inferred classification, and uncertainty.
- Full synchronized source/reconstruction/alternate-view comparisons plus
  three-frame sheets; preserve parent and candidate evidence for revisions.
- Quantitative reports, failures, unchecked regions, and review decisions.
  Motion checks apply only when motion is part of the candidate; mark them
  not applicable for a scene-only reconstruction rather than inventing results.
- A manifest with input hashes, code/model versions, seeds when applicable,
  parameter changes, artifact paths, and commands needed to reproduce the result.
- A simple HTML review page linking the videos, images, reports, and scene files.

## Geometry, semantics, and appearance

Match visible object masks and outlines, preserve semantic object structure,
and use materials that remain plausible from new camera views. Source-view RGB
agreement alone is insufficient.

Every asset needs an object category, editable dimensions/pose, material class,
source-frame evidence, and an observed/partially-observed/inferred designation.
Components of one semantic object must be represented by one assembly with named
connections. A mobile stand is a connected base, wheels/forks, mast, boom, and
rigging; independently placing these parts on the floor is not a valid stand.
Generalize this rule to tables (legs/frame/top), shelves, fixtures, and articulated
objects. Invisible support geometry is an explicit hypothesis, never a recovered
measurement. Attachment-gap tests do not establish dynamics or load-bearing
stability.

Fit geometry against segmentation and boundaries with explicit occlusion masks.
Keep realistic category dimensions and shape priors. If camera calibration and
silhouettes conflict, record the residual and revisit calibration instead of
deforming the object to an implausible shape. Masks curated by an agent are
approximate evidence requiring review; do not call them ground truth or SAM
segmentations. Report object-wise mask IoU and boundary residuals, along with
source-camera and off-axis renders. Do not claim whole-scene pixel correspondence
from one object's score.

Material coordinates belong to object surfaces. Use tileable, metric-scale
albedo/roughness/normal maps or procedural materials matched to the observed
material class. Do not project source-image people, cast shadows, highlights,
occlusion boundaries, or neighboring objects into albedo. Labels may be isolated
decals on the correct surface. Recovered intrinsic reflectance is not established
by matching a single lit photograph. Render at least left/right/raised/reverse
views for user review.

Learned reconstruction tools may produce geometry/appearance proposals. Retain model revision, seed, input
image/mask, predicted transform, and raw output. Register a proposal to the source
mask and semantic assembly; validate scale/connectivity before integration. Use
parametric collision, articulation, and visual geometry in the delivered scene.
The final scene representation must remain parametric rather than consist only
of fixed meshes. Learned meshes and Gaussian clouds are intermediate evidence
for fitting editable dimensions, assemblies, surfaces, and materials; they are
not substitutes for those parametric assets. Parametric surfaces may still be
tessellated for rendering, provided the generating parameters are preserved.

Keep scene edits and motion edits separately attributable. Re-audit contacts and
collisions whenever geometry changes. Kinematic playback and geometric checks
do not establish physical tracking or task success. Follow the receiving workspace's review authority. The EMBER-specific review policy is recorded below.

## Candidate review, including robot motion when supplied

When robot motion is in scope, prioritize the specified robot and hands, its
object interaction, and its scene.
The recovered human provides reference evidence; human skin perfection is not
the objective. Existing extracted human poses can remain unchanged while robot
motion is corrected. Do not introduce phase-dependent fitting objectives merely
because reach, grasp, transport, and release are useful review categories.

Every persisted motion or environment candidate change must have the following
evidence before it is promoted or used as the baseline for the next change.
This applies to candidate revisions, not every numerical solver step. Failed
candidates remain attributable and are not silently merged into a later result.

1. Preserve the parent revision and record code version, exact input hashes,
   changed parameters, affected frames, and the reason for the change. Bind the
   motion, collision geometry, visual geometry, object trajectory, and camera
   versions together. Never substitute a standalone room into a motion replay
   without declaring and checking that integration.
2. Render synchronized **three-panel videos**, not just three isolated frames:
   original footage, robot/environment from the source camera, and the same
   robot/environment from an alternate camera. Produce both parent and candidate
   versions with identical timestamps, cameras, dimensions, and playback rate.
   Cover the full affected clip so changes outside the edited window and at its
   boundaries remain visible. Add close-up frames for reported contact events.
   Also save synchronized three-frame sheets. Use the receiving project's
   renderer; its successful completion does not establish collision or semantic
   validity. For scene-only candidates, show the environment without inventing
   a robot trajectory.
3. Quantify robot self-collision, robot-scene collision, robot-object penetration,
   and object-scene penetration. Report affected frames/body pairs, maximum
   penetration in meters, contact clearances, collision-model representation,
   tolerances, exclusions, and coverage. Distinguish intended surface contact
   from penetration. Check transitions as well as endpoints; mark unsupported
   shapes, unchecked intervals, and failed checks explicitly. A human-surface
   audit cannot substitute for a robot collision report.
4. Report joint-limit violations, frame-to-frame root/joint changes, joint
   velocities/accelerations using the actual timebase, foot penetration and
   foot displacement during intended support, and hand-object gap/relative
   motion around grasp events. These are kinematic indicators, not proof of
   stable grasp forces or dynamically executable motion.
5. Compare projected robot landmarks, hand/object paths, object orientation,
   and interaction timing against source evidence where observable. State the
   annotation/pose-estimator provenance and uncertainty; inferred human joints
   are not robot ground truth. For environment changes also report per-object
   mask/boundary residuals and support/attachment checks. Do not hide source-view
   regressions behind lower collision counts or root-aligned errors.
6. Save before/after metric deltas plus worst-case frames, not only averages.
   Record review status as pending/accepted/rejected with reviewer and reasons.
   Missing visual or quantitative evidence leaves a candidate unreviewed.
   Record the reviewer and evidence according to the receiving workspace's
   review policy. The local EMBER clarification is recorded below. Never infer visual acceptance from a render
   completing successfully; quantitative failures remain failures.

## Conditional initial robot root-position adjustment

Apply root-placement changes only when the task authorizes embodiment adaptation
and arm-motion changes have been tried and are insufficient to reenact the task
without collisions. This document alone does not authorize changing a supplied
trajectory in a scene-only request.
Document those arm-only candidate IDs and their remaining collision/reach
failures first. Do not silently claim the root was recovered from the video.

Start with a small, explicitly recorded placement translation relative to the
fixed scene, preferring the floor plane and preserving supported foot height.
Preserve the original root trajectory as the baseline; record the initial
translation delta and any resulting trajectory adaptation separately. A changed
initial placement must propagate coherently through the sequence, rather than
introducing a first-frame jump or framewise teleportation. Keep joint limits,
temporal continuity, foot support, and hand/object reach in the checks above.

Do not move the camera, table, or reference object trajectory to conceal the
robot displacement, scale the robot, or treat this as approval for arbitrary
root rotations. Additional object/scene changes require their own attributable
candidates. Report world-space and source-image deviations alongside any
root-relative score. Root relocation is embodiment adaptation, not improved
human-pose estimation. It is accepted only through the same comparative review.

Existing example replays are review baselines, not automatically validated
collision-free trajectories. A standalone scene and its motion pairing remain
separate until their joint alignment/contact checks are performed.

## EMBER workspace profile (not a requirement for other projects)

For the six December 2026 G1 clips, use the
[reconstruction handoff](cluster/motion_pipeline/RECONSTRUCTION_HANDOFF.md)
to identify the reviewed robot and object pairs, matching room assets,
selection history and checks before tracking. It records which steps still
depend on saved evidence or manual choices.

Use JOSH with Pi3X scene initialization followed by Holosoma as the default
kinematic pipeline. For every manipulated object, export a timestamped world
position in meters and a unit quaternion (wxyz, object to world) in the same
Z-up room as the robot. Specify the body origin, scale, camera registration,
visibility, symmetry ambiguities and provenance of inferred intervals. Keep
the object track independent of grasp assumptions. Validate its reprojection
and support against the video. Replace any static duplicate in the replay.

Preserve the raw baseline. A documented global translation for floor alignment
is allowed before arm edits. Use trajectory optimization for localized contact
errors, preserving scene anchors and the distinct interaction in each clip.
Show the same three timestamps and camera views at every stage alongside the
full comparison videos. Require foot support, joint and contact checks before
dynamic tracking validation. Only a physically validated replay can be called
executable. Kimodo motion correction is an experimental candidate.

The approved G1 contact refinement from December 23, 2026 uses hierarchical
inverse kinematics over overlapping windows. Start directly from registered
Holosoma output, seat the soles vertically and freeze this parent. Preserve
the source clock and independent world object track. Try the arms with the
base and lower body locked. Record remaining rigid obstructions before allowing
any coherent horizontal placement change and recheck both feet afterwards.
Prefer local changes and increase the cost of deviation toward the shoulder,
waist and legs. Regularize jerk and track the uninvolved limb in space.

Use the version 2 capture specification in `cluster/motion_pipeline/README.md`.
Compare the grounded and refined robot with JOSH in the original image, marking
estimator uncertainty. Inspect the paired three-panel videos for approach
direction, release, object support and posture. Check joint limits, continuity,
support, penetrations at 240 Hz and each required hand separately. Report
missed frames even when contact with the other hand persists. Nearness alone
cannot establish a grasp. Keep the candidate separate from the approved
method until all evidence has been reviewed.

For the existing EMBER task, the target is G1 with DreamControl hands. The user
authorized conditional initial root-position adjustment on 2026-12-14 under the
restrictions above. This profile does not select an embodiment or grant trajectory
editing authority to an unrelated project.

Reconstruction review clarification (user instruction, 2026-12-15):

The user-only behavior/task-success restriction applies to trained-policy
evaluation, not scene extraction or motion retargeting. The agent may compare
reconstructions visually against source video and iterate on scene coherence,
contacts, and task semantics without waiting for user behavioral review. All
parent/candidate evidence and quantitative gates above remain required.
Visual acceptance is not proof of dynamic feasibility or policy performance.

Pre-training pickup prerequisite (user instruction, 2026-12-30):

Every retargeted motion included in the manipulation training set must first
demonstrate its intended object pickup in simulation. Replay the approach,
contact acquisition and lift with the actual robot/hand geometry and actuation,
gravity, native scene collisions and a freely simulated object at the documented
mass/inertia. The object must leave its original support through robot contact
and remain carried through the intended lift. Replaying the object pose,
resetting its state after initialization, attaching it to the hand, introducing
an artificial support or disabling relevant collisions cannot satisfy this gate.
An isolated static hold, wrist proximity or collision-free kinematic animation
is insufficient. Preserve each clip's task semantics and the independent video-
derived object track as comparison evidence, not as a command to the object.

Save complete raw states, contact/support evidence, quantitative collision and
continuity reports, and synchronized parent/candidate three-panel videos for
each included motion. Bind validation to the exact references, assets, masses
and controller. Report any prescribed robot-body motion explicitly; a pickup
under prescribed body motion does not establish free-body balance or trained-
policy success. All six current clips remain unvalidated against this gate.
Do not begin pilot training or retraining before the prerequisite is satisfied.
