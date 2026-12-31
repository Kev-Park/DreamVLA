import numpy as np

from cluster.motion_pipeline.prepare_measured_flexion_offsets import earliest_fault


def test_first_fault_precedes_larger_later_collision():
    clock = np.arange(20) * .1
    left = np.zeros(20); left[3:5] = .0035; left[15] = .006
    right = np.zeros(20); right[8:11] = .02
    name, start, end = earliest_fault({'right': right, 'left': left}, clock)
    assert name == 'left'
    assert abs(start-.3) < 1e-12 and abs(end-.4) < 1e-12


def test_short_safe_gap_stays_in_one_contact_event():
    clock = np.arange(20) * .05
    depth = np.zeros(20); depth[[3, 4, 6, 7, 15]] = .004
    _, start, end = earliest_fault({'digit': depth}, clock)
    assert abs(start-.15) < 1e-12 and abs(end-.35) < 1e-12
