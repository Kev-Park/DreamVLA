# DreamVLA documentation

## Get started

1. [Install the environments](ENVIRONMENTS.md).
2. [Acquire models and prepare assets](EXTERNAL_ASSETS.md).
3. [Generate motion references](REFERENCES.md).
4. Follow [pick and walk-and-pick](PICK_WALK.md) or [drawer and button](../contrib/drawer_button/README.md).
5. [Evaluate and render](EVALUATION.md), then add [DAgger rounds](DAGGER.md).

## Guides

| Topic | Guide |
| --- | --- |
| Installation and runtime selection | [Environments](ENVIRONMENTS.md) |
| Model files, scenes, and robot assets | [External assets](EXTERNAL_ASSETS.md) |
| Reference generation and dataset splits | [References](REFERENCES.md) |
| Pick and walk-and-pick commands | [Pick/walk workflow](PICK_WALK.md) |
| Drawer and button commands | [Drawer/button workflow](../contrib/drawer_button/README.md) |
| Drawer/button timing and data schema | [Data protocol](../contrib/drawer_button/docs/protocol.md) |
| Intervention and aggregation | [DAgger](DAGGER.md) |
| Success metrics and recordings | [Evaluation](EVALUATION.md) |
| Common errors | [Troubleshooting](TROUBLESHOOTING.md) |
| Python packages and task registration | [Architecture](PROJECT_STRUCTURE.md) |
| Source development | [Contributing](CONTRIBUTING.md) |
| Distribution contents | [Packaging](PACKAGING.md) |
| Distribution checklist | [Release checklist](RELEASE_VALIDATION.md) |
| Asset attribution and access terms | [Asset licenses](ASSET_LICENSE_REVIEW.md) |

Commands use absolute example paths. Replace them with your own workspace,
references, datasets, and checkpoints. Use an allocated GPU for simulation and
training; use the conversion environment for CPU data export.
