"""Acquire and retain a small clear patch through the complete contact schedule.

Choose the earliest failed contact rather than its largest later consequence.
Retain displacement until source whole-hand clearance, with fixed finger and
motor references. Full native and paired visual validation remain mandatory.
"""
from .retarget_grasp_patch import main


if __name__=='__main__':
    main(mode='earliest_patch')
