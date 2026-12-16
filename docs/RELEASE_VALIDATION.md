# Public workflow validation

Validation dates: 2026-12-06 and 2026-12-09. This is a technical qualification record, not a
reproduction of paper success rates. Public release is **not yet cleared**.

On 2026-12-15 the project owner waived further complete DAgger-workflow
qualification as a release requirement. The bounded mechanics checks below
remain evidence of interfaces, not a claim that a full public-data study or
its success rates were reproduced. Asset/visual and publication-history gates
remain separate. See [asset/license review](ASSET_LICENSE_REVIEW.md).

Publication decision (2026-12-15): keep this research repository's existing
history and prepare a separate public repository later. Routine development CI
checks the current tracked tree for weights; a full history audit is available
as the explicit `audit_history` workflow-dispatch option. Historical weights in
this private research repository are not a development-test failure. The final
public copy must still be weight-free: a normal Git clone preserves history,
so use a reviewed clean export or the sanitized publication mirror.

The audit used isolated Linux checkouts and new simulation, GR00T and conversion
environments. Source evolved during fixes: initial installation used `85869a4`,
most runtime checks used `548fd2a`, the revised complete installer used
`ff84613`, and collector/evaluator entrypoints used `56049dd`. These results do
not represent one immutable release candidate; rerun the release gates against
the final publication commit.

## Qualified components

| Component | Check and result |
| --- | --- |
| Packaging | Wheel, source distribution, source-to-wheel round trip and isolated wheel installation passed. No recognized weight files in current tracked files or built packages. Full workflows require the Git checkout, not just the lightweight package. |
| Installation | All three captured profiles installed into fresh prefixes. The revised complete installer passed, including a user-local CUDA compiler and actual CUDA kernel compilation. All three dependency closure checks passed. No host driver changes were made. |
| Local contracts | 23 package/setup checks passed; 68 additional CPU contracts passed in the fresh simulation environment. |
| Public acquisition | Default SONIC acquisition, Git LFS assets and public GR00T base acquisition passed. See [external assets](EXTERNAL_ASSETS.md). |
| Reference preparation | Stand, squat and button generation each produced one finite reference using the original IK budget. Inputs were existing retargeted examples; this does not qualify original human-motion generation/retargeting from scratch. |
| Simulation | Pick, walk-and-pick, drawer and button each initialized, reset, stepped and produced nonblack camera output. Tests used zero actions and checked numeric/media validity, not robot behavior. |
| Residual training | Each of the four tasks ran two optimizer updates, saved a checkpoint and resumed for one further update. Parameters and optimizer state were checked. This establishes mechanics, not convergence or success rates. |
| Recording/conversion | Production recording and conversion/export code passed explicit synthetic fixtures, with decoded video frames and exact recorded action/state array checks. A synthetic fixture is not a successful physical demonstration. |
| GR00T training | A real fine-tune optimizer update and inference export passed. A separate fresh process restored a full model/optimizer/scheduler/trainer checkpoint and advanced from step 1 to step 2. |
| GR00T service | The unchanged production service returned finite token/hand action chunks for two requests with reset between requests, using the temporary cached-backbone fixture described below. |
| Evaluation entrypoints | Nominal SONIC, the new pick smoke checkpoint and the new walk smoke checkpoint each completed real evaluator rollouts with finite MPJPE and episode outputs. Pick/nominal recorded 1,024 frames across two episodes; walk recorded 1,210 across two. These are execution checks, not performance estimates. |

## Cosmos test boundary

Public code keeps the normal Hugging Face model identifiers and authenticated
acquisition/loading path. Users obtain access under NVIDIA's terms and use their
own Hugging Face login. No cache-specific loader modification is shipped.

At the user's request, the runtime smoke test reused an existing Cosmos snapshot
(`9ce19a195e423419c349abfc86fd07178b230561`) rather than downloading those weights
again. A temporary generated checkpoint configuration pointed at the exact local
snapshot; model tensors were unchanged. The public loader was unchanged.
This proves cache-assisted runtime operation, not a fresh authenticated Cosmos
download. An earlier anonymous acquisition attempt returned HTTP 401.

## Collected-data extension (2026-12-09)

At `2c115bed`, the fresh environments were reused to connect actual simulation
recordings to the public GR00T training path. The residual checkpoint had only
three smoke updates; the input student had one. A marked synthetic calibration
fixture supplied the closed-finger pose. This tests interfaces and label
preservation, not physical grasp quality or scientific performance.

* The real DAgger collector completed two 64-frame episodes: student-driven
  (zero expert-driver frames) and expert-driven (64 expert-driver frames).
  Expert token labels were finite and on the FSQ grid; finger labels matched
  the requested open/closed command. Four student-driven frames carried close
  labels. Both recordings were retained by DAgger, which does not require task
  success in this mode.
* The production pick/walk HDF5 converter initially failed because SONIC's G1
  meshes were unresolved LFS pointers. The missing acquisition command was added
  to the README. All 65 required LFS payloads (52,642,960 bytes) were fetched and
  SHA-256/size verified against their committed pointers. The converter then
  passed in the fresh conversion environment.
* Both converted episodes preserved expert tokens and finger targets exactly,
  including the canonical finger-joint permutation. All 128 video frames decoded
  at 50 Hz. No token re-encoding was used. The converter's historical metadata
  text calls recorded tokens "executed"; for DAgger these are the counterfactual
  expert labels, including when the student drives.
* A real GR00T update on this collected dataset saved a full step-one checkpoint.
  Global step and optimizer step were both 1; loss was 1.49144149 and maximum
  sampled trainable-parameter change was 0.0001000166. This used the pick/walk
  relative-action convention and a bounded validation budget.
* That new checkpoint loaded in a fresh model process. Local and loopback-service
  inference matched exactly for the 40-step motion-token and both hand chunks;
  backbone features and RNG advancement also matched exactly. This reused
  Cosmos through a temporary generated configuration, with the public loader
  unchanged, as described above.

The first label attempt timed out during cold shader compilation/scene cooking
at its 450-second bound. Its logs were preserved. After the worker exited and
its orphaned telemetry process was verified and cleared, the same test passed
using the earlier qualified Kit cache. This is not a collector-logic failure.

The current index weight scan and 23 package/setup checks passed again. The
reachable-history scan still found the same 13 historical weight objects.
After preserving receipts and weight identities, the disposable step-one
checkpoint and its hardlinked inference fixture were removed: 25.55 GB
(23.80 GiB) of unique allocated storage. Reports, dataset statistics and the
small collected-data fixtures remain available for audit.

## Findings and remaining gates

* The auxiliary snapshot/restore diagnostic failed trajectory equivalence despite
  exact restored visible positions/velocities. Replaying identical actions diverged
  immediately; maximum joint-velocity difference reached 1.301 rad/s. Do not qualify
  snapshot stitching from this result. Current DAgger rescue uses an independent
  sibling rollout after reset; it does not call this snapshot/restore helper.
* The real expert collector completed one attempt with a legitimate no-grasp
  rejection and no collector errors. No retained successful physical demonstration
  was obtained from this smoke-trained checkpoint. Its QA wrapper also incorrectly
  compared the global motion-library size with the requested attempt budget; that
  accounting check was corrected without changing collector behavior.
* The bounded collected-data path above adds student/expert-driven recordings,
  conversion and a real training update. A complete failure-conditioned rescue
  round with a qualified public-default expert, physically successful base
  demonstrations and held-out task evaluation remains unqualified. Prior
  private-checkpoint migration evidence does not close this qualification gap.
  Further full-workflow verification was waived by the owner on 2026-12-15;
  it is no longer a release gate for this project.
* Legacy original-motion generation and retargeting remain outside the three
  qualified installation profiles. Existing retargeted examples do not establish
  that a new user can recreate those upstream assets.
* Kitchen dependency inspection found six unresolved filesystem references,
  including floor/wall texture paths; rendering also reported material errors.
  Three corresponding EXR payloads (3,198,763 bytes) were subsequently found in
  the local asset tree but excluded by the `*.exr` ignore rule. Exact upstream
  Poly Haven downloads were then verified against those copies; the README now
  provides `tools/acquire_kitchen_textures.py` to acquire them with pinned hashes.
  The three payloads were added to Git LFS on 2026-12-16. The later four-task
  scene fixtures completed; material warnings remain accepted by the owner.
  Additional MDL names from standalone USD inspection require Kit resolver context
  before calling them missing. Nonblack camera output does not establish scene
  fidelity. No replacement textures/materials were silently introduced.
* Media require human review. The four camera-check clips are 32 frames (0.64 s),
  not trained expert demonstrations or success-rate evidence.
* Reachable Git history contains 13 recognized historical weight objects. The
  current index/package weight scan passing does not make the existing Git history
  suitable for a weight-free public release. A clean publication export or a
  separately approved history rewrite is required.
* Asset/model redistribution rights and provenance need owner review, including
  reference motions, robot assets and separately licensed body-model data. The root
  license is noncommercial research/evaluation; it is not an unrestricted open
  source license.
* Bounded current/history text scans found no confirmed credentials. Binary files,
  archives, LFS payload contents and unreachable objects are not fully certified.

Do not infer experimental performance from these short smoke runs. Preserve the
per-check receipts and failed attempts when qualifying the final release commit.

## Owner asset decisions, 2026-12-16

Motion PKLs are excluded from the current tracked tree (6,125 paths); local
research copies and private history are preserved. Other local scene assets are
bundled, using Git LFS for binary USD/EXR files. The optional SMPL-fitting
mean-initialization HDF5 is used by `fit_seq.py` and remains bundled; the actual
body model remains external. Kitchen material warnings are accepted without
repair. See the updated asset review for source evidence and terms caveats.

The HTML's four closer clips are 128-frame, 2.56-second zero-action fixtures.
They support human review of asset appearance, placement and camera framing,
not trained behavior or success. Earlier short-fixture descriptions above are
historical records, not descriptions of these newer clips.
