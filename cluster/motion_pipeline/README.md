# Video-conditioned motion pipeline

User approval: December 16, 2026. One specification, runner and report format
replace clip-specific optimizer variants. Scene visuals and source artifacts stay
immutable. All six clips remain in scope; clips03/05 are initial integration cases.

## Stages and honest status

Implemented first: model preflight and AnyTO whole-trajectory geometric refinement.
`numerical_solve`, `trajectory_validated`, `executable` and `accepted` are separate.
The geometric refiner cannot set any of these to true. Full AnyTO dynamics
compilation, video losses, finger-force feasibility and controller validation are
still integration work, not capabilities implied by importing AnyTO.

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
