"""Refine the first native contact fault before subsequent larger violations.

Use a bounded, smooth digit-drive window and restore the original controls
after the first event cluster. Preserve later acquisition/carry references.
Every proposal needs a full fresh replay, and no prefix-only result qualifies
training. Body, physical-pose targets, scene and independent object stay fixed.
"""
from .prepare_measured_flexion_offsets import main


if __name__ == '__main__':
    main(fine=True, earliest=True)
