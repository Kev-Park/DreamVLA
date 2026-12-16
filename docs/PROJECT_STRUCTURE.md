# Code structure

DreamVLA is an external Isaac project with manager-based task environments.
One root Python distribution exposes common interfaces and the task adapters;
the full Git checkout supplies the simulator backend, scripts, and scene assets.

## Repository layout

| Path | Responsibility |
| --- | --- |
| `src/dreamvla` | CLI, environment management, and task catalog |
| `src/dreamvla/tasks` | Simulator-free interfaces for pick, walk/pick, drawer, and button |
| `Training/source/isaaclab_tasks` | Task scenes and observation, action, reward, reset, and termination terms |
| `Training/source/isaaclab` | Vendored Isaac Lab backend |
| `Training/scripts/reinforcement_learning/rsl_rl` | Pick/walk RL, collection, evaluation, rendering, and GR00T adapters |
| `contrib/drawer_button/dreamvla_drawer_button` | Drawer/button workflows and task implementations |
| `TrajGen` | Motion generation, retargeting, and reference refinement |
| `Sim2Real` | Robot descriptions and hardware-deployment utilities |
| `tools` | Setup, acquisition, and development tools |
| `checks` | Lightweight package and setup checks |

The root distribution installs `dreamvla`, `vla_sonic`, and
`dreamvla_drawer_button`. The latter two keep their existing import names.

## Task catalog

```bash
python -m dreamvla task list
python -m dreamvla task describe pick
python -m dreamvla task describe walk_pick
```

These commands do not import Isaac or allocate a GPU. Initialize AppLauncher
before loading simulator classes:

```python
from dreamvla.tasks import drawer

drawer.register()
cfg = drawer.load_config_class()()
```

Use `cameras=True` when selecting a camera configuration where available.
The catalog describes task interfaces; reference banks and policy checkpoints
are supplied by the workflow.

## Task families

Pick and walk-and-pick share the pick-HOI environment. Their reference banks,
initialization, timing, and collection settings distinguish the tasks.
Drawer and button share SONIC control, recording, conversion, and inference
transport, but use different scene, reward, reset, and success configurations.
Drawer/button episodes have a fixed ten-second cap. Pick/walk horizons are
configured by their references and rollout settings.

Token composition and hand interfaces differ between task families. Preserve
the selected workflow's action schema, normalization, joint order, and decoder
when moving data or models between stages.

## Simulator lifecycle

Manager-based environments assemble the MDP from observation, action, command,
reward, event, and termination terms. Task configuration classes compose those
terms; policy inference and dataset conversion remain outside the MDP.

Isaac Sim runs on NVIDIA Kit, which manages extensions and application startup.
DreamVLA's command-line workflows start Kit through AppLauncher. Headless mode
hides the interactive window while retaining camera rendering and file output.
There is no need to create a custom Kit extension to add a task or launch a job.

PhysX is the physics backend used by the tasks. Manager-based organization is
independent of physics-engine selection.

## Adding functionality

- Put reusable robot/sensor definitions with the task assets.
- Put shared MDP terms in the backend's shared MDP modules; keep task-specific
  rewards, resets, and success criteria with the task configuration.
- Put model adapters with `vla_sonic` or `dreamvla_drawer_button` as appropriate.
- Keep command-line scripts thin and put reusable recording/data logic in modules.
- Use explicit experiment configuration for references, horizons, token
  conventions, and training budgets.

See [contributing](CONTRIBUTING.md) for development commands.
