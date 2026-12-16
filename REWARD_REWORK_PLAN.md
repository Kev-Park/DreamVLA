# Reward configuration

Task rewards are configured through Isaac Lab's manager-based environment
classes under `Training/source/isaaclab_tasks` and the drawer/button task package.
Keep task-specific rewards with their task configuration. Shared MDP functions
implement reusable mechanics.

Record reward weights and termination settings with each trained expert. Changing
reward terms or scales defines a new training configuration; preserve the
corresponding environment and agent configuration beside the checkpoint.
See [architecture](docs/PROJECT_STRUCTURE.md).
