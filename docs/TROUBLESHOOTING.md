# Troubleshooting

## Installation fails

Use Linux x86_64 with glibc >=2.35 and the pinned environments. Do not combine
Isaac's and GR00T's Python/Torch stacks. The installer rejects an existing
destination; inspect the partial receipt, resolve the error, and choose a new
prefix. Keep the dependency source directories after editable installation.

## Simulator startup hangs or cannot create a renderer

Confirm an allocated NVIDIA GPU is available, the host driver exposes Vulkan,
and Isaac's license is accepted. A compute-only or MIG allocation may lack the
graphics capabilities required by camera rendering. Run:

```bash
"$SIM_PY" -I tools/validate_simulation.py --headless --device cuda:0 --steps 3
```

Cold shader compilation can take time. Inspect the process log before starting
a duplicate simulator. Headless operation still uses the graphics stack when
cameras are enabled.

## Mesh, USD, or texture cannot be loaded

Run `git lfs pull` in DreamVLA and materialize SONIC's G1 mesh subtree as described
in [asset setup](EXTERNAL_ASSETS.md). A small text file beginning with
`version https://git-lfs.github.com/spec/v1` is an unresolved pointer.
Keep collected USD dependencies at their authored relative paths. The drawer
cabinet also needs access to Isaac's asset service or a populated cache.

## GR00T or Cosmos returns an access error

Accept the model's access conditions, authenticate with your own Hugging Face
account, and use the same `HF_HOME` for download and runtime. Cached weights do
not necessarily eliminate metadata requests; allow normal Hub access.

If FlashAttention/DeepSpeed cannot find a CUDA compiler, export
`CUDA_HOME="$DREAMVLA_WORKSPACE/toolchains/cuda-12.8.1"` and prepend its `bin`
directory to `PATH` before starting GR00T.

## Student checkpoint loads incorrectly

Keep the model's config, processor, normalization/embodiment files, and weight
shards together. Match the embodiment tag and token/hand schema. Preserve the
SONIC decoder used to collect its targets. Do not use another run's statistics
to satisfy a missing companion-file error.

## Empty or invalid converted dataset

Check accepted episode counts, decoded video frames, label dimensions, finite
values, and recorded expert token/hand targets before fine-tuning. A reference
count is not an accepted demonstration count. Do not train on zero-filled tokens.

## Running out of GPU memory

Reduce parallel environments or inference concurrency. Put the GR00T server and
simulator on separately allocated devices where available. When fine-tuning,
record any change to effective batch size or gradient accumulation because it
changes the optimization schedule.

## No bundled reference file at an example path

Motion pools are generated inputs. Follow [reference preparation](REFERENCES.md)
and pass explicit paths to your own banks/base motions. The repository contains
generator code, not the example PKL datasets.
