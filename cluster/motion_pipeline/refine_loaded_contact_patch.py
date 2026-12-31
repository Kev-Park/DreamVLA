"""Relieve a small measured carry contact without replacing its acquired grasp.

Use the standard bounded hand-patch IK and paired collision/continuity reports,
but restrict the correction to four millimeters after acquisition. A predicted
geometric improvement is not evidence of native grasp stability or clearance.
"""
from .retarget_grasp_patch import main


if __name__=='__main__':
    main(mode='carry_relief')
