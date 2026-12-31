"""Propose transient single-digit motor relief from an attributed contact peak.

These are offline command trajectories, not feedback control or a qualification
change. Each is replayed with unchanged native actuation and collision rules.
"""
import numpy as np


def propose(time, reference, peak_seconds, column, initial):
    from .prepare_native_acquisition import smooth
    time=np.asarray(time);reference=np.asarray(reference)
    assert reference.shape==(len(time),14) and 0<=column<14
    assert time[0]<peak_seconds<time[-1]
    onset=max(time[0],peak_seconds-.18)
    finish=min(time[-1],peak_seconds+.35)
    pulse=smooth((time-onset)/(peak_seconds-onset))*(1-smooth((time-peak_seconds)/(finish-peak_seconds)))
    direction=np.sign(initial[column]-reference[-1,column])
    assert direction!=0
    amplitudes=[0.,.03,.06,.09,.12,.18,.25,.35]
    proposals=np.tile(reference,(len(amplitudes),1,1))
    low,high=sorted([initial[column],reference[-1,column]])
    for k,amount in enumerate(amplitudes):
        proposals[k,:,column]=np.clip(reference[:,column]+direction*amount*pulse,low,high)
    return proposals,dict(method=__doc__,column=int(column),peak_seconds=float(peak_seconds),
        support_seconds=[float(onset),float(finish)],opening_amplitudes_rad=amplitudes,
        settled_motor_endpoint_preserved=True,other_finger_commands_bitwise_preserved=True)
