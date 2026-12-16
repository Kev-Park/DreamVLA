# Release checklist

## Source and assets

- Select the exact source revision to distribute.
- Exclude policy weights, generated motion pools, datasets, credentials, and
  local output directories.
- Verify redistribution terms and retain third-party notices.
- Upload required Git LFS objects and check that a new clone materializes them.
- Inspect source archives, wheels, and release attachments as well as Git files.

## Repository and package checks

```bash
python -m pytest checks -q
python tools/check_release_weights.py
python tools/check_release_paths.py
python tools/check_release_weights.py --history
python -m build --sdist --wheel --no-isolation
```

The history scan checks reachable named objects; run it against the repository
that will actually be published. Filename scans do not inspect arbitrary binary
payloads. Review secrets and bundled assets separately.

## Installation and workflow checks

From the distributed source, create a new workspace, obtain public model inputs,
resolve Git LFS assets, and follow the installation and task guides. Verify:

- Environment profile checks and simulator startup.
- Robot/task asset loading and camera output.
- A short residual training run with checkpoint save/resume.
- Recording conversion with matching frame, label, and episode counts.
- A GR00T update and loading of its exported checkpoint/processor.
- Student service startup and a closed-loop evaluation/rendering command.

Keep command-line examples, required files, and troubleshooting guidance aligned
with the distributed source. Scientific results should identify their model,
data, configuration, training budget, and evaluation protocol.
