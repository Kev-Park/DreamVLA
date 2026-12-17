# Motion extraction comparison — 2026-12-17

## Decision and scope

User selected Holosoma for initial human-to-G1 retargeting. The four requested
papers were assessed using their methods, evaluations, limitations and official
release documentation. This is a paper/code readiness assessment, not results
on our videos. No new extractor jobs were launched in this assessment stage.
All six source clips remain in scope. The stopped AnyTO carry06 solve stays
stopped; existing reconstructions are preserved as historical results.

Recommended comparison: original GVHMR baseline, GEM video estimation, SAM 3D
Body, and an explicitly separate JOSH alignment arm. HSfM is ineligible for the
current single-view recordings unless synchronized extra views exist.

## Paper assessment

### GENMO, now named GEM — 2505.01425v1

Dual estimation/generation training combines video evidence with a learned
motion prior. Outputs include SMPL body motion and global trajectory. This is
the closest direct temporal replacement. Table 1 shows global-position gains
but worse foot sliding than GVHMR; Table 2 shows mixed local-pose gains, not a
uniform improvement. Its occlusion result uses best-of-ten sampling, which we
must not imitate with hidden selection. Test video-only estimation, without
text-generated transitions. It does not establish grasp or scene feasibility.

[Paper](https://arxiv.org/html/2505.01425v1),
[official rename](https://research.nvidia.com/labs/dair/gem/),
[code and checkpoint instructions](https://github.com/NVlabs/GENMO).
The release offers GEM-SMPL, a video-only demo and static-camera support.
GEM-X is a separate extension, not an unnoticed substitute for this paper.

### JOSH — 2501.02158v3

Jointly optimizes human motion, camera parameters and dense scene geometry from
pretrained initial estimates. Contact-to-scene and persistent-contact terms
provide alignment and reduce sliding. Useful for our floor/table registration,
but visible contact evidence and good initialization matter. Persistent static
contact is not a model of carrying a moving crate. Static-camera footage also
offers little parallax. Scene point clouds would remain intermediate evidence
for our parametric environment. JOSH3R is a faster, less accurate alternative;
it should not silently replace JOSH.

[Paper](https://arxiv.org/html/2501.02158v3),
[release](https://github.com/genforce/JOSH).
Current code uses VIMO/DECO and supports Pi3X, differing from paper configurations.
Its documented long-video path concatenates chunks without global bundle
adjustment. Freeze the variant and audit chunk boundaries. Dependencies were
tested with 24GB VRAM; downloadable prerequisite checkpoints are documented.

### HSfM — 2412.17806v2

Joint bundle adjustment reconstructs humans, scene pointmaps and cameras from
multiple views of the same instant, using human size and keypoint associations
to establish approximate metric scale. The paper assumes cross-view identities.
It is not a temporal monocular motion extractor. Our different clips and
different-time frames cannot serve as synchronized views of one pose. Exclude
from the present blind motion comparison; retain for future multi-camera data.

[Paper](https://arxiv.org/html/2412.17806v2),
[code](https://github.com/hongsukchoi/HSfM_RELEASE).
The released pipeline combines DUSt3R, ViTPose, HMR2, WiLoR and SMPL-X fitting;
model downloads and a custom-data demo are documented.

### SAM 3D Body — 2602.15989v1

Single-image estimation of body, feet and hands using MHR, with optional mask
and keypoint prompts and a dedicated hand decoder. Strong candidate for our
bent/occluded poses and hand evidence. The paper reports EMDB MPJPE61.7mm for
DINOv3 versus73.0mm for GENMO, but this is pose accuracy, not temporal stability
or task feasibility. It does not jointly model human-object interactions.
Framewise predictions require explicit temporal/world alignment; raw and
processed tracks must remain separately attributable. MHR needs a validated
joint mapping to Holosoma, not an assumed SMPL-X ordering.

[Paper](https://arxiv.org/html/2602.15989v1),
[code](https://github.com/facebookresearch/sam-3d-body),
[access instructions](https://github.com/facebookresearch/sam-3d-body/blob/main/INSTALL.md).
Official DINOv3 and ViT-H checkpoints exist. Their Hugging Face gates are separate
from SAM3 and SAM 3D Objects; existing access to those does not prove Body access.

## Holosoma adoption and remaining integration gates

`prepare_holosoma.py` is the initial format adapter, not a replacement optimizer.
It uses the first22 joints of original GVHMR SMPL24, matches Holosoma's named
SMPL-X body order, applies the explicit proper Y-up to Z-up rotation, preserves
30Hz timing, and writes hashes and height provenance. It rejects overwritten
outputs, malformed arrays, unsupported FPS and missing original receipts.
Reference local Holosoma revision: `8d5864a4033714cc0dd64b05fcd849ac3a0612c8`.

The later runtime must verify that revision/configuration and the approved
retargeting environment. Body-only initialization uses the same Holosoma
G1 recipe for every eligible extractor. We must capture its actual ground/scale
normalization and output frame count before replay in the fixed room. The
local implementation's self-collision constraints are configurable and disabled
by default, so invoking Holosoma alone cannot certify clearance.

DreamControl fingers and object/scene-aware refinement remain required for final
task motions. A body-only comparison is a diagnostic stage, not completion of
the project. Do not silently apply the current historical robot corrections,
rejected static seed, fixed grasp template, or AnyTO motion to an extractor arm.

## Proposed blind evaluation protocol

1. Use all six complete original clips with identical decoding, timestamps and
   person identity. Preserve source hashes. Each method has a pinned revision,
   checkpoint hash, documented camera assumptions and a fixed inference recipe.
2. First compare human extraction: synchronized source footage, source-camera
   overlay and an alternate view. Use identical colors, skeleton markers,
   framing, speed and rendering quality. Native body topology can leak method
   identity, so use a common body skeleton for primary comparison; hand evidence
   is a separately identified availability track, not fabricated for body-only
   methods. Preserve each method's native parameters for inspection after voting.
3. Keep one unedited extraction arm per method. Any temporal fitting, prompt
   corrections, scale fitting or camera registration is recorded and shown as a
   separate processed arm. Use one fixed camera transform per clip where valid;
   no framewise alignment that could conceal root drift. No time warping.
4. Then compare the same eligible human outputs through a frozen Holosoma body
   recipe. This distinguishes extraction failures from embodiment adaptation.
   Any later contact/AnyTO correction is a third experiment, not part of the
   extraction ranking.
5. Randomize opaque candidate labels and order independently per clip. Keep the
   mapping outside the review folder and omit method names from video overlays,
   URLs and HTML. Do not cherry-pick generative seeds; declare seed/sample count
   beforehand. Do not display numeric rankings until the user submits ratings.
6. Ask for paired preference and scores for source-pose fidelity, motion timing,
   task semantics (e.g. under versus around the table), temporal continuity,
   foot grounding and hand/object relationship. Include tie/unusable options.
   Preserve each clip's distinctive motion rather than rewarding generic poses.
7. Independently report landmark reprojection, valid-frame coverage, root/joint
   discontinuities, velocity/acceleration, foot sliding, and applicable robot
   collision/grasp checks. Detector agreement is not 3D ground truth; no MPJPE
   claim on our footage without measured reference joints. Sampled collision
   checks and human visual preference do not establish robot executability.

Before inference, check machine resource limits and approved environments. New
method-specific environments and checkpoint access need their normal setup
review. Availability above means a public release was verified, not that it has
already been installed or authenticated on Bluesclues.
