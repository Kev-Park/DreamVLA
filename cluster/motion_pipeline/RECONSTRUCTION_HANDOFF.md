# Six-clip reconstruction handoff · 23 December 2026

Use this record to identify the reviewed G1 references on the
`demo-reconstruction` branch. The [reconstruction contract](../../SCENE_RECONSTRUCTION_CONTRACT.md)
covers other captures. The [runner guide](README.md) describes the solvers.
The six clips reached visual review and kinematic checks. Physics tracking
has yet to be tested.

## Start with the paired exports

On Bluesclues, `E` means `$HOME/kevin/eval_videos`. In the local EMBER workspace,
`D` means `out/demo_vid/world_motion_20261222`. Substitute `clip01` through
`clip06` for `C`. These are recorded artifact locations. The Git repository
contains code and documentation. Reproduction also requires the original
videos, external models, fitted scene assets and saved intermediate results.

- Open `D/normal_review/index.html`. The matching manifest is
  `D/normal_review/comparison.json`. Its paths are relative to the manifest.
- Use **`normals_20261223_v5/C/refined.npz` and the adjacent
  `object_world.npz`** under either root. Keep the entire folder. Here
  `parent.npz` is the selected articulated grasp immediately before normal
  optimization. The earlier grounded Holosoma baseline is a separate file.
- Read `report.json` for the clip, input paths and SHA-256 values, transforms,
  hand selection, contact interval, support, joint limits and motion statistics.
  Use `grasp.json` for per-frame digit gaps, static tests and collision counts,
  `normals.json` for witness points and normals, and `source_view.json` for
  projected landmarks. Retain both MP4s and both JPG sheets.
- Resolve the scene, registration and replay from the **same clip's**
  `report.json → input_sha256`. Preserve the matching assets and receipts.
  Original paths in receipts can be absolute. When moving a bundle, verify
  digests and record the path mapping separately. Keep original receipts intact.

| Clip | Interaction | Frames | Robot SHA-256 prefix | Object SHA-256 prefix | Digit pair / moving | Static / moving | p95 drift, mm |
|---|---|---:|---|---|---:|---:|---:|
| 01 | Table bottle, right | 210 | `ae7056de8426` | `2a27c5c8d099` | 55/55 | 55/55 | 11.23 |
| 02 | Table bottle, right | 216 | `f73c6fbf99a7` | `08294e29ea85` | 47/47 | 47/47 | 9.52 |
| 03 | Low bottle, right | 297 | `25d1c6ffbcae` | `abcfca6306ec` | 88/88 | 88/88 | 89.98 |
| 04 | Low bottle, right | 324 | `c3b228d1d62c` | `645fda9d3431` | 106/106 | 106/106 | 23.99 |
| 05 | Crate, both | 285 | `b59fdd53dea8` | `3fe330420129` | 122/122 | 93/122 | 17.88 |
| 06 | Crate, both | 258 | `873ca53747b4` | `8abd8700ac2c` | 121/125 | 121/125 | 2.98 |

Use the full hashes in the manifest for integrity checks. Among 543 frames
with object speed above 5 cm/s, 539 passed the thumb plus index-or-middle
2 mm test on every required hand. Clip06 missed frames 232–235 (zero-based).
The optimistic static screen passed 510 frames. It projects digit gaps below
1 mm to contact and tests gravity balance with four friction directions,
friction capped at 0.5 and up to 50 N normal force per hand. Check clip05
for support failures even when the digits are close. Drift measures the
largest distal geometry displacement in object coordinates relative to the
first moving frame. Clip03 warrants particular attention. Actual dynamic
slip and contact forces remain unknown.

## How the inputs were built

The paths below are relative to `E` unless specified. The early scripts
encode capture-specific assumptions, paths and output locations. Preserve
their original inputs before attempting a rebuild. A fresh capture needs
its own camera fit, object identities, support choices and manual review.

1. **Room.** The source is `$HOME/kevin/incoming/demo_vid/C.mov` at 30 Hz.
   [Scene construction](../build_demo_scene_v12.py) builds on prior room
   versions, [manual landmarks and masks](../demo_v12_annotations.json),
   [background observations](../match_demo_static_background.py),
   [MoGe depth and intrinsics](../extract_demo_moge_evidence.py),
   [table outlines](../extract_demo_table_evidence.py) and surface-local
   materials. [Table fitting](../fit_demo_depth_table.py) uses monocular
   depth as relative evidence. The table, mobile stand
   and room boundaries use [assembly fitting](../build_demo_depth_assemblies.py),
   [room planes](../extract_demo_room_planes.py), [camera fitting](../fit_demo_joint_scene_camera.py)
   and [cloth fitting](../fit_demo_cloth_ridges.py). Check the stand's
   mast-to-base connection, floor support, object outlines and novel views.
   Occluded extensions, materials and scale include estimates. Retain the
   editable parameters and material assets even if a render cache exists.
   SAM 3D object proposals are optional evidence. They are separate from
   the SAM 3 image masks used for object tracking.
2. **Appearance and collisions.** The [room export](../export_holosoma_room_comparison.py)
   reads `demo_reconstruction_v12_joint_camera_20261214/assemblies/C/parametric_assemblies.json`,
   `demo_reconstruction_v12_cloth_ridge_fit_20261214/C/room_planes.json`
   and a cached `scene.glb` for rendering. The [collision export](../materialize_demo_registered_collision_scene.py)
   fits per-part proxies. Use `demo_reconstruction_v12_registered_collision_remaining_20261215/C`
   except for clip03, which uses `demo_reconstruction_v12_clip03_registered_collision_exact_20261215/clip03`.
   Keep `scene.xml`, its dependencies, `collision_scene_receipt.json` and
   the linked `replay_receipt.json`. Inspect proxy coverage and exclusions.
   The final review videos show selected collision geometry. The textured
   room and its full visual inventory require the separate appearance assets.
3. **Human.** [Full extraction](../extract_josh_full.py) uses the external
   JOSH checkout and its models in the `motion_josh` environment. Decode
   zero-based RGB frames, run SAM 3, TRAM and DECO preprocessing, then JOSH
   with Pi3X initialization. Keep `motion_extraction_20261217/josh_full/C`,
   including `numeric_validation.json`, chunk `scene.pkl` files and body tracks.
   The [adapter](../prepare_full_holosoma.py) requires one full person track,
   chains optimized cameras across the shared frame, drops the duplicate,
   undoes the intrinsics crop and recovers 22 joints from SMPL. Check chunk
   boundaries. The run used no global bundle adjustment.
4. **Robot.** [Holosoma](../chain_full_holosoma.py) uses the `hsretargeting`
   environment and `examples/robot_retarget.py --task-type robot_only --data-format smplx`
   with Z-up joints and height from the median neutral body shape. Retain
   `motion_extraction_20261217/holosoma_josh/inputs/C.receipt.json` for scale
   and floor offset. The [DreamControl mapping](../render_holosoma_comparison.py)
   exports the 29 body joints with neutral hands and adjusts the camera
   consistently with retargeting. Use `holosoma_josh/review/C/dreamcontrol_motion.npz`
   and `view_inputs.npz` under the same study. The room export records a
   constant first-camera rigid registration in
   `motion_room_comparison_20261221/josh/C/audit.json`.
5. **Object.** Manually seeded start and end image boxes give forward
   and backward [optical tracks](../track_demo_interactions.py). The boxes in
   `demo_interaction_review/C/tracking.json` identify the relevant
   [SAM 3 instance](../segment_josh_objects.py). [Association](../observe_josh_objects.py)
   checks continuity, appearance, person exclusion, mask interiors and RGB
   correspondence before sampling optimized JOSH depth on available frames.
   Table and floor anchors constrain metric scale per chunk. Keep the
   masks and evidence under `object_depth_20261222`. [The fit](../fit_josh_objects.py)
   combines projected bounds, valid depth inliers, temporal smoothing and
   rest support. Its prior is `worldr8/C/object_world.npz`, with `worldr11`
   for the clip05 fit. [The replay](../review_world_motion.py) then corrects
   object-to-room clearance independently of the G1. Use
   `object_depth_20261222/fit2/C/{object_world.npz,association.json}`.
   Review masks, rejected samples, inferred spans and support in
   `D/josh_calibration/C`. Only translation was fitted. Rotation comes from
   the fixed per-clip prior. The calibration folder's robot predates the
   selected reference.

The object trajectory is dense even though depth evidence is sparse.
The following counts come from `association.json → summary`. The depth
column counts keyframes that passed the final geometric check. Inferred
frames use temporal and geometric constraints. The last column gives the
largest additional translation from the object-to-room clearance pass
in the calibration report. Inspect the crate support surfaces before
turning these targets into physics tests.

| Clip | Depth-supported / keyframes | Inferred frames | Max clearance correction, mm |
|---|---:|---:|---:|
| 01 | 12/43 | 0 | 0 |
| 02 | 31/44 | 0 | 0 |
| 03 | 26/61 | 23 | 0 |
| 04 | 19/66 | 33 | 0 |
| 05 | 40/58 | 27 | 65.34 |
| 06 | 28/53 | 34 | 18.95 |

## How the six references were selected

The historical run used saved trials and visual selection. A fresh
[version 2 capture](specs/clip03_kinematic.json) runs hierarchical IK
directly from the eight exported inputs. It does not recreate the historical
selection or run grasp and contact-normal refinement automatically.

1. Register Holosoma once, adjust root Z per frame against the floor or mat
   and preserve joints, XY and heading. The historical baseline is
   `grounded_parent_20261223_v1/C/refined.npz` from `worldr5/C/support.npz`.
2. [Hierarchical IK](../locality_ik.py) tries arms first and penalizes
   deviations more strongly toward the torso and legs. Review rigid
   obstructions before permitting a common XY change. Recheck foot support,
   continuity and contacts over overlapping 64-frame windows with 20 frames
   of overlap. The IK column lists seed lineage in order. Every selected
   trial compares against the same grounded baseline for that clip.
3. [Source audit](source_view.py) compares grounded and selected trajectories
   with JOSH in source pixels. Wrist deviation flags frames to inspect.
   Judge the reach route, timing, contact realization and clearance using
   synchronized video. Preserve the distinct action in each clip.
4. [Articulated grasp](grasp.py) searches wrist poses and digit closure
   against bottle walls or both crate rails. The target starts six frames
   before first movement. It ends at the last frame for bottles or one
   frame after last movement for crates. Arm and waist corrections precede
   a supported hip pivot. A retry uses previous miss evidence and starts
   again from the selected IK. Preserve the failed trial for provenance.
5. [Contact normals](contact_normals.py) adjusts active arms and fingers
   while keeping the body placement, object and interval fixed. It checks
   opposition and estimated load balance and can back off to the parent.
   Clip02 alone also tested an elevated tabletop approach with
   `--over-edge` over frames 32–135. This reduced the measured relative
   wrist path from 1.044 m to 0.684 m.

| Clip | IK seeds → selection | Grip version and mode | Retry evidence | IK XY, mm | Extra grip XY, mm |
|---|---|---|---|---:|---:|
| 01 | 1 → 2 → 7 | 7 centered | 3 | −2.1, −28.5 | −140.0, +110.4 |
| 02 | 1 → 4 → 5 | 5 default | none | −68.9, −33.0 | 0, 0 |
| 03 | 1 → 4 → 5 | 7 centered | none | −39.7, +72.9 | 0, 0 |
| 04 | 1 → 4 → 5 | 9 balanced | 3 | −24.5, +110.8 | 0, +110.0 |
| 05 | 1 → 6 | 7 centered | none | −280.5, +197.4 | 0, 0 |
| 06 | 1 → 6 | 9 balanced | 3 → 7 | −347.1, +246.1 | +13.7, −1.6 |

These shifts are **already in the robot trajectory**. Inspect
`repair.json → placement.offset_xy_m` and the grip report's `retry` and
`pelvis_pivot` for full precision and vertical corrections. The local
selection manifests are `D/locality_review/selection.json` and
`D/grasp_review/selection.json`. The trial history is in
`D/grasp_review/attempts.csv`. Remote IK directories use
`locality_ik_20261223_vN`, local copies use `locality_ik_vN`, and grips
use `grip_20261223_vN` in both locations.

Recorded source versions for the selected paths follow. Matching an entry
script alone does not pin dependencies. Verify the associated input hashes.

| Stage | Version → Git revision |
|---|---|
| IK | 1 → `4ad9414a`, 2 → `694d531a`, 4 → `f47c37bd`, 5 → `9df3d2f3`, 6 and 7 → `f9154669` |
| Grip | 3 → `ce207b13`, 5 → `d261239d`, 7 → `536a362a`, 9 → `da63f51c` |
| Normal pass and review | solver 5 → `5a8bcc7e`, review page → `c327fdd2` |

### Replaying the last stages from existing evidence

The following example uses the historical clip02 inputs in the original
workspace. Run from the repository root with a fresh output root, after
the workspace resource checks. The environment provides MuJoCo 4.2.0, SciPy 1.17.1,
OSMesa, OpenGL, FFmpeg and ffprobe. The name `kimodo` refers to the
environment. These final solves use neither Kimodo diffusion nor AnyTO.

```sh
E="$HOME/kevin/eval_videos"
C=clip02
PY="$HOME/kevin/envs/kimodo/bin/python"
OUT="$E/clip02_replay_$(date +%Y%m%d_%H%M%S)"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES=-1

# Recreate a separate source audit from the saved grounded and IK stages.
"$PY" -m cluster.motion_pipeline.source_view \
  "$E/grounded_parent_20261223_v1/$C" "$E/locality_ik_20261223_v5/$C" \
  "$E/motion_extraction_20261217/holosoma_josh/review/$C/view_inputs.npz" \
  "$OUT/source/$C.json"

# Independently replay the final pass from the selected grip.
"$PY" -m cluster.motion_pipeline.contact_normals \
  "$E/grip_20261223_v5/$C" "$OUT/normals/$C" --over-edge
```

To rerun the grasp search, use the [grasp commands](README.md#experimental-dreamcontrol-grasp-refinement)
with `E/source_gap_20261223/C.json` or a regenerated source audit,
`E/object_depth_20261222/fit2/C/association.json`, the original MOV and
a fresh output folder named for the clip. Apply the mode and retry evidence
in the table. For clip06, grip 7 used grip 3 as evidence and grip 9 used
grip 7. A new run with current code is a new candidate.

**December 24 update.** [Unified refinement](README.md#unified-g1-refinement)
now handles the transition between stages. It preserves independent
calibration and makes automatic choices from the current run. Keep the
December 23 references as the reviewed baseline. Both run modes (fresh
and resumed after IK) produced identical final robot and object NPZ files,
grasp reports, normals and source-view diagnostics for all six clips in
the December 24 comparison. See `D/combined_review/index.html` locally.

The subsequent [regression study](REGRESSION_STUDY.md) adds supported-grasp
retry eligibility and selection among complete trajectories. Its artifacts
are in `D/combined_20261224_quality` and `D/quality_review`. The original
approved and unified runs remain separate. Use the manifest's selected
`result`, which can be a grasp parent after rejecting a normal proposal.

**Historical capture boundary.** As of `c327fdd2`, [the v2 runner](kinematic.py)
writes a projection-only `source_view.json`. The grasp CLI expects a
separate audit containing `clip` and `input_sha256` with a unique
`refined.npz` next to `repair.json` plus `view_inputs.npz`. The historical
`source_view.audit_saved` also expects a separate parent directory referenced
by the IK report. V2 embeds `grounded.npz` in the candidate directory and
uses a textual parent label. For those older runs, renaming the projection
report will fail. Keep the saved source audits
for the six existing clips.

After copying the complete result directories locally, run the following
from the repository root in a shell with Python, NumPy and ffprobe available.
This builds a separate review page. The selection and comparison manifests
are saved study records generated separately from the HTML.

```sh
D="../out/demo_vid/world_motion_20261222"
python -B cluster/motion_pipeline/grasp_review.py "$D/review_copy" "$D"/normals_20261223_v5/clip0[1-6]
```

## Checks before tracking

- **Clock and axes.** Both NPZs use the same zero-based `time` in seconds
  at 30 Hz. Positions are meters in the clip's Z-up room. Rotations are
  active wxyz quaternions. The object arrays are `position` and
  `quaternion_wxyz` at the object body origin. The modeled center of mass
  used for the normal test may differ from this origin.
- **XML frame.** The stored room-world poses already include registration.
  To replay in the local collision XML, invert the replay receipt's
  `rigid_transform` once for **both** the pelvis and object. Subtract the
  translation and apply the inverse rotation to positions. Premultiply
  orientations by that inverse rotation. Follow `set_pose` in
  [review_world_motion.py](../review_world_motion.py). If importing the room
  in world coordinates, keep the exported robot and object in that frame.
  Do not reapply camera registration, scale, grounding or XY shifts.
- **Joint mapping.** `qpos` has 50 columns. Its first seven are pelvis XYZ
  and wxyz. The remaining 43 are radians, matched to `joint_names[1:]`.
  The first of 44 names denotes the single floating joint. Map the 29 body
  and 14 hand joints by name. The left hand precedes the right arm in the
  saved array. Each hand stores thumb, middle, index. The existing
  [continuous action configuration](../../Training/source/isaaclab_tasks/isaaclab_tasks/manager_based/interactive_motion_tracking/g1/motion_tracking_pick_env.py)
  expects thumb, index, middle. The [pick token wrapper](../../Training/scripts/reinforcement_learning/rsl_rl/vla_sonic/token_action_wrapper.py)
  uses a right-hand scalar and holds the left hand open. It cannot represent
  the recorded two-hand grasps as configured.
- **Review.** Compare the source, source-camera reconstruction and alternate
  view at the same three timestamps for parent and candidate, then inspect
  the full videos through approach, lift and release. Check both feet against
  their actual support, joint limits, root steps, velocity, acceleration,
  jerk and each required hand. `sole_min_z` alone misses raised supports.
  All six exports had zero joint-limit excess and zero detected penetrations
  above 1 micrometer in the [240 Hz scan](../window_contact_ik.py). This scan
  samples enabled MuJoCo contact pairs involving the robot. Check object
  versus static geometry separately. Sampling cannot certify swept clearance.
- **Physics boundary.** The reference replay prescribes robot and object
  poses. For a later tracking test, validate the named joint mapping and
  initial placement first. Keep one movable object, initialize it from
  the reference, verify its mass, inertia, friction and collision geometry,
  and let simulated contacts move it. Keep the measured track as a target.
  Check balance, tracking, lift, slip and release under physics before
  claiming execution. No tracking policy has been evaluated on this bundle.
  All six reports retain `accepted=false` and `executable=false`.

### Read-only check of the local bundle

Run with Python and NumPy from `D`. This verifies full manifest hashes,
the selected grip parents, timing and unchanged calibration. It does not
run inference, optimization or simulation.

```python
from pathlib import Path
import hashlib, json
import numpy as np

root = Path("normal_review")
rows = json.loads((root / "comparison.json").read_text())
assert [r["clip"] for r in rows] == [f"clip{i:02}" for i in range(1, 7)]
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

for row in rows:
    clip = row["clip"]
    d = root / row["path"]
    assert d.resolve() == (Path("normals_20261223_v5") / clip).resolve()
    for f, expected in row["sha256"].items():
        assert digest(d / f) == expected, (clip, f)
    assert digest(d / "parent.npz") == digest(root / row["parent"] / "refined.npz")
    doc = json.loads((d / "report.json").read_text())
    assert doc["clip"] == clip and doc["complete"]
    assert not doc["accepted"] and not doc["executable"]
    with np.load(d / "refined.npz") as q, np.load(d / "object_world.npz") as obj:
        with np.load(Path("josh_calibration") / clip / "object_world.npz") as prior:
            for k in ("position", "quaternion_wxyz", "time"):
                np.testing.assert_array_equal(obj[k], prior[k])
        n = len(q["time"])
        assert q["qpos"].shape == (n, 50) and len(set(q["joint_names"])) == 44
        np.testing.assert_array_equal(q["time"], obj["time"])
        np.testing.assert_allclose(q["time"], np.arange(n) / 30, atol=1e-5)
        assert np.isfinite(q["qpos"]).all() and np.isfinite(obj["position"]).all()
        for rot in (q["qpos"][:, 3:7], obj["quaternion_wxyz"]):
            np.testing.assert_allclose(np.linalg.norm(rot, axis=1), 1, atol=1e-5)
    print(clip, n, digest(d / "refined.npz")[:12], digest(d / "object_world.npz")[:12])
```
