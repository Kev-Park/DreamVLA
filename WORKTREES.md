# Working with multiple checkouts

Use separate checkouts or detached Git worktrees when running independent
experiments. Keep generated datasets, reference pools, model caches, and outputs
outside each checkout; configure absolute paths in the launching shell.

Editable installs refer to their original source paths. For independent source
versions, create separate managed workspaces rather than changing files beneath
an environment used by another process. Keep dependency sources at the revisions
specified by the environment profiles.

See [installation](docs/ENVIRONMENTS.md) and [development](docs/CONTRIBUTING.md).
