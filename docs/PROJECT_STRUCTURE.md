# External, manager-based DreamVLA project

## One installable project

The root `pyproject.toml` defines one distribution, `dreamvla`. Its editable
install exposes several Python packages for source development. The release
installation requirement is one setup operation for the whole workflow,
including managed compatible runtimes, not a code-only package install.
A subpackage is a code ownership/import boundary, not another environment,
repository, process, or separately installed dependency.

Isaac and GR00T still require their own compatible runtime profiles.
One project does not mean forcing their incompatible Python/Torch versions
into one interpreter or making the user install each environment manually.
`python tools/setup.py create --prefix PATH` now orchestrates the three
captured profiles and clones their pinned dependencies together. Fresh-host,
asset/model provisioning and legacy generation-profile qualification remain
release work; see [environment setup](ENVIRONMENTS.md).
The pinned simulator backend is a dependency of the
external project; project-specific tasks should progressively leave its tree.

## Implemented task interface

```text
src/dreamvla/
  environments/             captured runtime profiles and recreation tooling
  tasks/
    catalog.py              lazy, explicit task-family entry points
    pick/                   static-pick task interface
    walk_pick/              walk-and-pick task interface
    drawer/                 contributed drawer task interface
    button/                 contributed standing-button task interface
```

`python -m dreamvla task list` and `task describe NAME` work without Isaac,
Torch, or Gym. The catalog records the existing environment/config/runner
entry points; it is not a complete checkpoint recipe or every legacy variant.
After AppLauncher initializes the simulator, callers can use:

```python
from dreamvla.tasks import drawer

drawer.register()
cfg_class = drawer.load_config_class()
cfg = cfg_class()
```

The loader returns the existing class object. It does not subclass it,
instantiate it early, change its defaults, or replace existing Gym IDs.
Camera variants are selected explicitly with `cameras=True`; contributed
drawer/button use the same config entry for both cases, so camera behavior
continues to be configured by their existing workflow.

Existing imports and launchers remain valid. Environment implementation
still lives in the vendored task tree and contributed package. This step
establishes the public boundary; it does not claim that physical extraction
of all backend code is complete.

## Responsibility split for subsequent extraction

Only populated, justified packages should be added:

| Package | Owns | Does not own |
| --- | --- | --- |
| `assets` | Robot articulation, actuator, sensor and reusable prop configurations | Per-task success or rewards |
| `tasks/mdp` | Shared observation, reward, reset, command and termination functions | Model inference servers |
| `tasks/<task>/mdp` | Task-specific reset/reward/success/reference behavior | Copies of common robot definitions |
| `tasks/<task>/config/g1` | Concrete G1 scene, manager-term composition and task defaults | Every historical experiment override |
| `control` | SONIC token composition, decoding, FSQ and hand-command adapters | GR00T training loss |
| `policies` | Residual actor and GR00T inference interfaces | Scene creation |
| `data` | Recording schema, conversion, normalization and manifests | Collection scheduling |
| `workflows` | Collection, evaluation, rendering and DAgger orchestration | Hidden changes to a task's MDP |
| `experiments` | Explicit references, experts, horizons, interventions and training recipes | Shared mechanics |

For example, a drawer-only success change belongs in drawer MDP/config;
a shared camera writer belongs in workflows/data; a different takeover
window belongs in an experiment recipe. Splitting by author would obscure
these boundaries.

## What the tasks share

Pick and walk-and-pick currently use the same pick-HOI environment family.
Walking is distinguished by its reference bank, initialization/phase,
timing and recipe rather than a second copied environment. Their two public
interfaces deliberately resolve to the same config classes. Selecting
`walk_pick` alone does not select a reference bank or reconstruct a study.

Drawer and standing-button share the contributed robot, SONIC controller,
camera, recorder, policy transport and conversion infrastructure. Their scene,
rewards, resets, reference conventions and success conditions differ:
drawer measures opening; the contributed button task measures fingertip
proximity with phase/upright/foot constraints, not a simulated depression.
The accepted contributed horizon is 10 seconds, while pick/walk horizons
remain controlled by their references and study settings.

Across both families, camera/recording and launcher utilities are candidates
for consolidation, but policy interfaces must remain explicit. The
contributed expert has 64 token plus two hand-primitive channels, and its
student uses 64 plus two seven-joint hand vectors. Historical pick/walk
expert adapters include a different hand-command interface. Token
composition, normalization and checkpoint companions also differ by recipe.
These are not interchangeable configs merely because the robot is G1.

## Manager-based environments, scripts and Kit

Manager-based means the MDP is assembled from configured observation, action,
command, reward, event, termination and other manager terms. DreamVLA keeps
that structure; task-specific subclasses and configuration terms remain
appropriate. It is independent of whether the launcher has a GUI.

Kit is NVIDIA's application framework underneath Isaac Sim. It loads
extensions and provides the application lifecycle, scene and event/update
infrastructure. Isaac Sim is a Kit application. A standalone script still
starts and uses Kit; the choice is how our code controls that application.

A headless script is an executable workflow that starts AppLauncher with
no interactive window, creates environments, runs a loop and writes files.
It can still render cameras and produce videos. A Kit extension is a plugin
with a manifest/dependencies and startup/shutdown hooks, typically loaded
by a Kit application. Extensions can provide UI, services or simulation
functionality; an extension is not necessarily graphical.

DreamVLA's public research workflows should remain standalone/headless
scripts with thin CLI entry points. They already use Kit extensions
internally. A custom interactive viewer could later justify a separate
extension; task code does not need to become one.

## Consolidation performed

The contributed action implementations now share
`SonicLatentAction._decode_and_scale_actions` for history updates, decoder
input assembly, CPU/CUDA ORT invocation and joint-target scaling.
`SonicLatentAction`, `DreamVlaSonicLatentAction` and `TeacherRepairAction`
retain their own token-composition logic, unchanged. Shared SONIC asset paths
and robot-joint initialization live in `isaac/sonic_common.py`; drawer's old
reset import remains available for compatibility.

Frozen pre-refactor method fixtures check token-stage source equivalence,
execution order and exact numerical output with NumPy-backed CPU/CUDA-path
test doubles. The reset function is checked as an exact syntax-tree move.
These are mechanical parity checks, not new simulator/performance results.
Any later extraction that changes task configuration or runtime behavior
requires task-level validation; task success takes precedence over code reuse.

## Physics and rendering

The accepted DreamVLA simulator uses PhysX. This organization change leaves
that selection, solver parameters, control decimation and renderer intact.
Recent upstream Isaac Lab releases expose backend/preset choices, including
physics and rendering choices, but availability depends on the release and
task. This pinned project is not thereby compatible with every backend.
Manager-based versus direct is an environment organization choice, not a
physics-engine choice. Changing engines requires separate runtime and
performance qualification.

Upstream references:
- [External project organization](https://docs.nvidia.com/isaaclab/3.0/developer-tools/build-your-own-project-or-task)
- [Manager-based and direct MDPs](https://docs.nvidia.com/isaaclab/3.0/concepts/direct-and-manager-mdp)
- [Backends and presets](https://docs.nvidia.com/isaaclab/3.0/concepts/backends-and-presets)
- [Isaac Sim workflows](https://docs.isaacsim.omniverse.nvidia.com/latest/introduction/workflows.html)
