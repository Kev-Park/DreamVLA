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
parametric collision and articulation geometry where practical, with generated
mesh detail as visual geometry. A Gaussian cloud is not a physics asset.

Keep scene edits and motion edits separately attributable. Re-audit contacts and
collisions whenever geometry changes. Kinematic playback and geometric checks
do not establish physical tracking or task success. The user reviews behavior.

Current v12 candidate retains the inherited estimated scene scale and v10 motion.
Its connected stand, table outline fit, and surface-local materials are complete
as a preliminary scene stage. SAM 3D inference and subsequent proposal integration
remain separate stages and must not be described as completed by this builder.
