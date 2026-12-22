# Workflow utilities

The task entry points are described in the [documentation index](../docs/README.md).
This directory contains reusable dataset/metric utilities and runtime contract tests.

| Tool | Purpose |
| --- | --- |
| `convert_sharded.sh` | Parallel HDF5 conversion followed by an ordered merge |
| `convert_incremental.py` | Reuse an exact converted prefix and convert appended episodes |
| `merge_lerobot.py` | Assemble one LeRobot dataset from contiguous shards |
| `verify_merge.py` | Compare merged data with an equivalent full conversion |
| `mpjpe_report.py` | World and root-translation-aligned MPJPE from trajectory dumps |
| `gpu_slots.py` | Coordinate startup memory reservations on a shared GPU host |

See [conversion](FASTER_CONVERSION.md) and [evaluation](../docs/EVALUATION.md).
Conversion helpers require the conversion runtime. Reservation bookkeeping is
separate from a site's scheduler and resource-allocation policies.

`test_*.py` files cover the supported controller, recorder, export, data, and
simulator interfaces. Run selected tests using an environment with their required
dependencies; tensor/model tests use the simulation or conversion runtime, while
AST-only checks run in the lightweight development environment.

## Reconstruction branch

The `demo-reconstruction` branch retains the video-to-scene reconstruction and
motion-comparison tools removed by the public `main` branch's historical-study
cleanup. Its simulator/runtime foundation includes the Isaac Sim 6.2 migration.
Start with the repository-root
[scene reconstruction brief and contract](../SCENE_RECONSTRUCTION_CONTRACT.md).
The research tools retain experiment-specific inputs and separate approved
environments; merging the current runtime does not certify those experiments
as simulator-tested or turn their kinematic replays into executable policies.
