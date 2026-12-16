# Packaging

## Distribution contents

The root `pyproject.toml` builds one `dreamvla` distribution containing:

```text
dreamvla/                 CLI, environment management, task interfaces
vla_sonic/                pick/walk policy and transport adapters
dreamvla_drawer_button/    drawer/button workflows and task adapters
```

Install from the repository root. Do not also install the standalone
`contrib/drawer_button` distribution into the same environment; both contain
the same import package.

The lightweight wheel/sdist contains Python interfaces, runtime profiles, and
license notices. Full workflows use the Git checkout, vendored backend, scripts,
and Git LFS assets. Keep the checkout available for editable installs.

## External inputs and outputs

The repository does not ship policy weights or motion-reference PKL pools.
Users download public pretrained models and generate their own task references,
datasets, normalization statistics, and task policies. Scene/robot assets are
included through Git LFS. See [asset setup](EXTERNAL_ASSETS.md).

Preserve model configuration and normalization companions with any checkpoint
you export. Optional SMPL fitting includes numeric mean initialization data;
the SMPL body model is obtained separately under its terms.

## Build

```bash
python -m pip install -e '.[dev]'
python -m pytest checks -q
python -m build --sdist --wheel --no-isolation
```

Retain the notices listed in `THIRD_PARTY_NOTICES.md` and the distribution's
license-file configuration. Use the [release checklist](RELEASE_VALIDATION.md)
when preparing a source repository or binary distribution.
