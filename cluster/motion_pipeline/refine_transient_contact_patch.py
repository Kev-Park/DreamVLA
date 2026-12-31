"""Repair the first brief contact geometrically and restore the original grasp.

Use a bounded whole-hand displacement, ordinary arm/waist IK and smooth pulse.
This is an offline proposal; it cannot qualify without complete native pickup,
dense collision/continuity and synchronized parent/candidate visual evidence.
"""
from .retarget_grasp_patch import main


if __name__=='__main__':
    main(mode='contact_event')
