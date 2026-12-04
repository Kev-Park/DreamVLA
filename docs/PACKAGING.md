# Package consolidation boundaries

## Implemented first step

One root `pyproject.toml` builds a distribution containing:

```text
dreamvla/                    common CLI, environment profiles, source discovery
dreamvla_drawer_button/      existing drawer/button package, unchanged import name
vla_sonic/                  existing pick/walk adapters, unchanged import name
```

The latter two are packaged from their existing source directories, so current
training/evaluation script imports and reference-generator content hashes are
preserved. Old entry points still exist. The compatibility `contrib/drawer_button`
distribution is retained for historical setups; install the root distribution
alone in new environments. Do not install both distributions over the same files
in an existing environment.

The root package does not import or register all tasks on import. Isaac task
registration remains after AppLauncher where required. The vendored backend
and its package setup remain necessary for simulation; this is not an upstream
Isaac Lab 3.0 migration or a new physics backend.

## Comparison with public robotics projects

[UWLab](https://github.com/UW-Lab/UWLab) is the closer architectural reference:
project-owned task/assets/RL integration over an explicitly pinned Isaac Lab
dependency. [RSL-RL](https://github.com/leggedrobotics/rsl_rl) is the reference
for a compact algorithm library with clean interfaces; it is not a replacement
for the task/asset/data-release structure DreamVLA needs. Neither project's
current dependency versions are adopted by reorganizing our package.

## Preserved research boundaries

Packaging does not change observations, actions, controller composition,
normalization, reference timing, collection horizons, intervention sampling,
expert-history semantics, training budgets or success criteria. The historical
cached-feature/head training and the contributed native online GR00T launcher
remain different recipes. No single automatic DAgger implementation is claimed
to reproduce every historical experiment.

## Remaining work

The external task-family API is now available under `dreamvla.tasks` with
simulator-free catalog commands and explicit post-AppLauncher config loading.
See [project structure](PROJECT_STRUCTURE.md). It retains the existing class
objects and IDs; it does not yet relocate their implementations.

- Extract project tasks/assets and shared MDP functions from the vendored Isaac
  tree, retaining its narrowly required framework compatibility patches.
- Consolidate repeated recorder, policy transport and orchestration plumbing
  behind versioned task contracts, using known-case regression checks.
- Publish asset/model manifests with weights, statistics, base revisions,
  references and exact metric definitions.
- Validate a genuinely fresh full profile reconstruction on a suitable Linux
  host, then repeat task-level runtime and performance checks. Wheel tests and
  matching installed versions are narrower evidence.
