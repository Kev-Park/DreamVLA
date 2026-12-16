# Development

## Source installation

Use the full checkout for simulator work. For CLI/package development without
simulation dependencies:

```bash
python -m pip install -e '.[dev]'
python -m dreamvla --help
python -m pytest checks -q
```

Use the managed simulation, GR00T, or conversion interpreter for runtime changes.
Dependency revisions and package pins are recorded in the environment profiles.

## Task changes

Load simulator-dependent modules after AppLauncher. Keep task registration
explicit and preserve the action/observation schema expected by checkpoints.
Put shared mechanics in reusable modules and task-specific rewards, resets,
and success predicates in the task configuration. See [architecture](PROJECT_STRUCTURE.md).

For changes to timing, model inputs/outputs, rewards, token composition, or
normalization, update the corresponding configuration and data documentation.
Treat them as new experiment settings rather than packaging changes.

## Checks

```bash
python -m pytest checks -q
python tools/check_release_weights.py
python tools/check_release_paths.py
python -m build --sdist --wheel --no-isolation
```

Drawer/button contracts have their own suite:

```bash
python -m pytest contrib/drawer_button/tests
```

Use a small task rollout for changes to simulation, action decoding, rendering,
or recording. Check output shapes, finite values, frame alignment, and the task's
numeric success criteria. Keep large outputs outside the repository.

## Documentation

Start new user-facing material from `docs/README.md`. Use environment variables
from the installation guide, explicit user-supplied data/checkpoint paths, and
commands that match the current CLI. Keep dependencies and technical constraints
in the guides; keep experiment logs, machine-specific operations, and audit
reports outside the published documentation.
