"""Resolve local digit-drive changes below the previous 0.025-radian step.

Diagnostic reference data only. Use fresh matched physical slots and native
baselines; materialize and fully revalidate any useful proposal. The physical
finger prior, body, independent object path and native physics remain fixed.
"""
from .prepare_measured_flexion_offsets import main


if __name__ == '__main__':
    main(fine=True)
