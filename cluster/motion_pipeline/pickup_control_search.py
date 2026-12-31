"""Bounded digit/timing proposals ranked by complete free-object replays.

This is reconstruction control synthesis, not a policy or a success judge.
Static holds are only seeds. Every proposal must reacquire from the original
start with the production actuator limits and the complete scene present.
"""
import numpy as np


def cost(case):
    # Position error alone can prefer a low hop ending near the original support
    # over a longer genuine pickup. Rank complete task progress as well; this is
    # only proposal selection, never the independent mechanical approval gate.
    error=case['mean_error_during_lift_m']
    if error is None:error=case['final_object_error_m']
    ratio=case['maximum_object_lift_m']/max(case['reference_lift_m'],.005)
    # Complete carries with deep contact must not become search elites merely
    # because their object track is accurate. These are the existing native
    # diagnostic limits, not a reward or a substitute for the dense audit.
    # Older traces without SDK separations retain their historical task cost;
    # missing telemetry must still fail the independent qualification gate.
    contact_cost=(20.*max(0.,case.get('maximum_native_hand_object_penetration_m',0.)-.003)
                  +40.*max(0.,case.get('maximum_native_nonhand_object_penetration_m',0.)-.001))
    carry=case.get('unsupported_carry_task_metrics')
    if carry:
        return ((carry['carry_mean_object_error_m'] if carry['carry_mean_object_error_m'] is not None else case['final_object_error_m'])
                +.5*case['final_object_error_m']+.5*max(0.,.9-ratio)
                +.3*max(0.,.9-carry['carry_near_reference_fraction'])+.1*max(0.,.8-carry['carry_contact_fraction'])
                +.3*max(0.,.9-carry['actual_unsupported_fraction_during_reference_carry'])
                +.1*(not carry['endpoint_mechanism_satisfied'])+.1*(not carry['endpoint_stable'])+contact_cost)
    return (error+.5*case['final_object_error_m']+.5*max(0.,.9-ratio)
            +.3*max(0.,.9-case['close_to_reference_during_lift_fraction'])
            +.1*max(0.,.8-case['both_required_hands_contact_fraction_during_lift'])+contact_cost)


def proposals(cases, manifest, iteration, count, seed):
    rng=np.random.default_rng(seed+iteration)
    profiles=[dict(label=f'adaptive_{iteration}_{j}',per_clip={},per_clip_timing={}) for j in range(count)]
    for clip in manifest['clips']:
        ranked=sorted([c for c in cases if c['clip']==clip['clip']],key=cost)
        # Do not average a rare complete pickup together with two distant
        # failures merely to fill three elite slots. Keep the search local to
        # comparably good hypotheses; repeatability is still checked separately.
        elite=[c for c in ranked if cost(c)<=cost(ranked[0])+.05][:3]
        def vector(c):
            p=c['profile']
            return np.r_[p['parameters'],p.get('time_offset_s',0.),p.get('ramp_duration_s',.65),p.get('velocity_lead_s',0.),
                         p.get('closure_time_offset_s',p.get('time_offset_s',0.)),p.get('closure_ramp_duration_s',p.get('ramp_duration_s',.65))]
        values=np.array([vector(c) for c in elite]);mean=values.mean(0)
        spread=np.maximum(values.std(0),np.r_[np.full(6,.035),.055,.055,.08,.06,.04,.08,.06])
        # Acquisition/opposition timing and later load-stage closure timing are
        # distinct. Collapsing them reapplies a successful load correction while
        # the hand is still acquiring the object, even for the alleged incumbent.
        low=np.r_[np.full(6,-.24),-.45,-.45,-.25,.2,0.,-.5,.15]
        high=np.r_[np.full(6,.24),.45,.45,.5,.65,.15,max(float(clip.get('last_timestamp_s',0.)),float(values[:,11].max())+.5),2.]
        samples=np.clip(rng.normal(mean,spread,(count,13)),low,high)
        samples[0]=vector(ranked[0])
        # The incumbent retains its exact ramp behavior, including zero commands.
        for j,v in enumerate(samples):
            for side,cols,opposition in [('left',slice(0,3),6),('right',slice(3,6),7)]:
                if side not in clip['active_hands']:v[cols]=0.;v[opposition]=0.
            profiles[j]['per_clip'][clip['clip']]=v[:8].tolist()
            profiles[j]['per_clip_timing'][clip['clip']]=dict(time_offset_s=float(v[8]),ramp_duration_s=float(v[9]),velocity_lead_s=float(v[10]),
                closure_time_offset_s=float(v[11]),closure_ramp_duration_s=float(v[12]),ramp=ranked[0]['profile'].get('ramp',False) if j==0 else True)
    return profiles
