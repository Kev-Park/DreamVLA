# Dataset conversion

The pick/walk workflow uses the pinned SONIC `convert_isaac_hdf5_to_lerobot.py`
exporter. For the standard command, see [pick/walk conversion](../docs/PICK_WALK.md#convert-to-lerobot).

## Parallel conversion

Split inputs into contiguous slices of the globally sorted HDF5 input list.
Convert each slice into its own dataset, then merge with `merge_lerobot.py` in
that same order. The merge renumbers episode/frame indices and preserves video
payloads. Bound parallel workers to available CPU, memory, and disk bandwidth.

`convert_sharded.sh` is a shell wrapper for a SONIC checkout with a
`.venv_data_collection` environment. Set `GR00T_WHOLEBODYCONTROL_DIR` to that
checkout before using it. The managed conversion environment can instead invoke
the exporter directly. Do not assume the wrapper creates a conversion environment.

## Normalization

Train on the merged cumulative dataset. In the pinned GR00T implementation,
combining shard datasets uses min/max envelopes of per-dataset q01/q99 values,
which differ from percentiles over their union. Those values affect normalization.

Let GR00T generate whole-dataset `stats.json` and `relative_stats.json` from the
merged data. Do not copy cached global statistics from an individual shard.
Keep the codec and encoding settings consistent when comparing training data.

## Incremental conversion

`convert_incremental.py` reuses an existing converted prefix when its HDF5 sources
match the exact ordered prefix of the new input list. It converts appended
episodes, merges in order, and drops cached global statistics. Preserve source
identities and use a new destination so completed datasets remain intact.
