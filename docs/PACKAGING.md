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

## Weight-free public release

User decision (2026-12-04): ship the public repository and release artifacts
without any model weights. In particular, the custom SONIC encoder must not be
bundled, committed, uploaded as a release asset, or implicitly redistributed by
the installer. This also applies to residual experts, GR00T checkpoints,
decoders and exported inference engines.

The complete setup must explain how users supply their authorized external
weights and required companions (statistics, configuration and base-model
identity), validate their paths, and report missing requirements explicitly.
The code must not substitute a different encoder/model to hide a missing file.
Publishing a dependency/format manifest is distinct from publishing weights.

Independent reproduction audits may use explicitly provided private weight
fixtures. Keep them outside version control, record their provenance/checksums,
and delete temporary copies and temporary checkouts after preserving small
audit logs. Never remove original research checkpoints during audit cleanup.

Before public publication, audit Git/LFS contents and history, submodules,
source distributions, wheels and release attachments for weights. The existing
wheel check is a package-content check, not evidence that repository history
or every upstream dependency has already been audited.

The 13 legacy `.pt` files under `Sim2Real/deploy/policies` were removed from
the Git index on 2026-12-06; existing local copies were retained and ignored.
The release filename check rejects newly tracked weight files. Historical
objects remain in the private research repository by owner decision; publication
will use a separate, reviewed weight-free copy. Routine CI checks current
tracked files. Run `python tools/check_release_weights.py --history` against the
actual public repository before publishing it (or dispatch CI with
`audit_history` enabled). A normal Git clone copies historical objects too;
create the public repository from a clean export or sanitized mirror. See
[external assets](EXTERNAL_ASSETS.md) for manifest requirements and audit scope.

## Remaining work

The external task-family API is now available under `dreamvla.tasks` with
simulator-free catalog commands and explicit post-AppLauncher config loading.
See [project structure](PROJECT_STRUCTURE.md). It retains the existing class
objects and IDs; it does not yet relocate their implementations.

- Extract project tasks/assets and shared MDP functions from the vendored Isaac
  tree, retaining its narrowly required framework compatibility patches.
- Consolidate repeated recorder, policy transport and orchestration plumbing
  behind versioned task contracts, using known-case regression checks.
- Publish asset/model dependency manifests describing external weights,
  statistics, base revisions,
  references and exact metric definitions.
- Extend the [fresh-environment qualification](ENVIRONMENTS.md#fresh-environment-qualification-2026-12-06)
  to release targets/containers and task-level runtime/performance checks.
  The three software profiles and empty-stage PhysX startup have passed on
  one Linux host; assets/models, legacy generation tools and full task workflows
  remain separate qualification gates.
