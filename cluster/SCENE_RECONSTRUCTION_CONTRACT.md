# Video-grounded parametric scenes

V12 user requirements: match visible object masks and outlines, preserve semantic
object structure, and use materials that remain plausible from new camera views.
Source-view RGB agreement alone is insufficient.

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

SAM 3D produces geometry/appearance proposals. Retain model revision, seed, input
image/mask, predicted transform, and raw output. Register a proposal to the source
mask and semantic assembly; validate scale/connectivity before integration. Use
parametric collision, articulation, and visual geometry in the delivered scene.
The user's current goal explicitly excludes fixed meshes as the final scene
representation. Learned meshes and Gaussian clouds are intermediate evidence
for fitting editable dimensions, assemblies, surfaces, and materials; they are
not substitutes for those parametric assets. Parametric surfaces may still be
tessellated for rendering, provided the generating parameters are preserved.

Keep scene edits and motion edits separately attributable. Re-audit contacts and
collisions whenever geometry changes. Kinematic playback and geometric checks
do not establish physical tracking or task success. Trained-policy behavior requires user review. Reconstruction visual assessment follows the December 15 exception below.

## Robot-first candidate review (user authorization, 2026-12-14)

Prioritize the G1 with DreamControl hands, its object interaction, and its scene.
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
   `render_demo_frozen_examples.py` supplies the basic frozen three-panel replay;
   its render receipt alone does not provide collision or semantic validation.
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
   Under the December 15 EMBER/AGENTS.md clarification, the agent may visually
   review reconstruction behavior, task semantics, and comparative videos,
   recording the reviewer and evidence. User-only behavioral review applies
   to trained-policy evaluation. Never infer visual acceptance from a render
   completing successfully; quantitative failures remain failures.

## Permitted initial G1 root-position adjustment

The user permits changing the initial G1 root position when arm-motion changes
have been tried and are insufficient to reenact the task without collisions.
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

The December 12 frozen examples are a review baseline, not validated collision-
free trajectories. The newest standalone room candidate and its motion pairing
remain separate until their joint alignment/contact checks are performed.

## Reconstruction review clarification (user instruction, 2026-12-15)

The user-only behavior/task-success restriction applies to trained-policy
evaluation, not scene extraction or motion retargeting. The agent may compare
reconstructions visually against source video and iterate on scene coherence,
contacts, and task semantics without waiting for user behavioral review. All
parent/candidate evidence and quantitative gates above remain required.
Visual acceptance is not proof of dynamic feasibility or policy performance.
