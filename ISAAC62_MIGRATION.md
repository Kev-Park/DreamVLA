# Isaac Sim runtime

DreamVLA uses Isaac Sim 6.2 with its vendored Isaac Lab backend and PhysX.
Use the [managed environment setup](docs/ENVIRONMENTS.md) rather than installing
a separate upstream Isaac Lab package over the backend.

Initialize AppLauncher before importing simulator-dependent task modules.
Headless workflows still require graphics support when rendering cameras.
Keep robot articulation, joint ordering, action scaling, reference timing,
normalization, and SONIC decoder identity consistent with the selected policy.

See [architecture](docs/PROJECT_STRUCTURE.md), [task workflows](docs/README.md),
and [troubleshooting](docs/TROUBLESHOOTING.md).
