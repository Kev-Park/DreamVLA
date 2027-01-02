"""Correct repeated contact errors using the effects of earlier command changes.

Each column is a measured finite change under one *entire* earlier command.
Solve for a small combination that preserves the acquisition point, pulls
the pelvis back and keeps the hands near the demonstrated carry. Reuse the
certified ankle trajectory. An inactive hand grazing the room gets a separate
finger-only correction. Run and evaluate new rollouts before retaining any
change. There is no simulator-state feedback at execution.
"""
import argparse
from pathlib import Path
import json
import hashlib
import numpy as np
from scipy.optimize import lsq_linear

from .carry_refinement import fade
from .contact_score import load_episode
from .coupled_patch import run_proposals
from .grip_clock import measured_grip
from .reference_diagnostics import RegisteredModel, digest
from .support_ik import leg_hash


def source(b):
    doc = json.loads((b["path"]/"report.json").read_text())
    path = Path(doc["study"]["command_bank"]["path"])
    assert digest(path)==doc["command_bank_sha256"]
    bank = json.loads(path.read_text())
    assert bank["ramp_approach"]=="after_reset_v1" and not bank.get("online")
    clip = b["cases"][0][0]["clip"]
    meta, = [s for s in bank["clips"] if s["clip"]==clip]
    return doc,meta


def observe(b,doc,links,times):
    """Use actual free poses in metres. Require the whole diagnostic window."""
    ix = [doc["native_link_names"].index(k) for k in links]
    ys = []
    for r,_ in b["cases"]:
        z = load_episode(b["path"],r)
        ticks = z["time"][z["native_link_index"]]
        if ticks[-1] < times[-1]-.06:
            return None
        pos = z["native_link_position"][:,ix,:]
        assert np.isfinite(pos).all()
        y = np.column_stack([np.interp(times,ticks,v) for v in pos.reshape(len(ticks),-1).T])
        ys.append(y.reshape(len(times),len(ix),3))
    return np.array(ys)


def weighted_correction(A,g,sigma,penalty,ridge):
    """Small regularized least squares in the span of measured edits."""
    Y = A.reshape(len(A),-1).T
    assert Y.shape[0]==g.size
    diag = np.sqrt(sigma**2+(ridge*penalty)**2)
    result = lsq_linear(np.vstack([Y,np.diag(diag)]),np.r_[g.ravel(),np.zeros(len(A))],
                        bounds=(-.45,.65),method="bvls")
    assert result.success and np.isfinite(result.x).all()
    return result.x/max(1.,np.abs(result.x).sum()/2.8)


def identify(m,t,q,obj,names,c,blocks,b,doc,legs,close,lift,end):
    """Ignore scans with an edited placement or a different lower-body solution."""
    sides = c["active_hands"]
    markers = ["wrist_yaw","hand_thumb_2","hand_index_1","hand_middle_1"]
    links = ["pelvis","left_ankle_roll_link","right_ankle_roll_link"]
    links += [s+"_"+k+"_link" for s in sides for k in markers]
    # Compare the pelvis, both feet and the actual grasp from before load
    # to body recovery, with denser observations around acquisition.
    times = np.unique(np.r_[np.linspace(max(1.,close-.88),close,6),
                            np.linspace(close,lift+.15,6),np.linspace(lift+.21,
                            min(end,t[-1]-.06,lift+3.3),18)])
    base = observe(b,doc,links,times)
    if base is None:
        raise ValueError("selected observation is truncated")
    gathered = []
    seen = set()
    archive = {}
    leg_id = leg_hash(b["arms"][:,legs])
    for v in blocks:
        if v is b or v["variant"]=="control":
            continue
        if leg_hash(v["arms"][:,legs])!=leg_id:
            continue
        if v["root"] not in archive:
            archive[v["root"]] = source(v)
        aux,spec = archive[v["root"]]
        assert all(aux[k]==doc[k] for k in ("seed","physics_dt","observation_noise",
                                           "manifest_sha256","assets_sha256","sonic_sha256"))
        if (v["variant"] in spec.get("settle_time_s",{})
            or any(spec.get("initial_xy_m",{}).get(v["variant"],[]))):
            continue
        if len(v["cases"]) < 2:
            continue
        d = v["arms"].astype(float)-b["arms"]
        motor = v["hands"].astype(float)-b["hands"]
        if np.max(abs(d))<.006:
            continue
        key = hashlib.sha256(np.asarray(d,dtype="<f4").tobytes()).digest()
        if key in seen:
            continue
        seen.add(key)
        effect = observe(v,aux,links,times)
        if effect is None:
            continue
        if np.abs(effect.mean(0)-base.mean(0)).max()>.56:
            continue
        pressure = np.linalg.norm(motor)/np.sqrt(len(t))
        size = np.linalg.norm(d)/np.sqrt(len(t))
        gathered.append((v,d,effect.mean(0)-base.mean(0),effect.std(0),size,pressure))
    if len(gathered)<4:
        raise ValueError((c["clip"],"not enough different edits",len(gathered)))
    data = [it[0] for it in gathered]
    motion,Y,spread,size,pressure = [np.stack([it[j] for it in gathered]) for j in range(1,6)]
    assert not motion[:,:,legs].any()
    mean = base.mean(0)
    peak = np.max(np.linalg.norm(Y,axis=-1),axis=(1,2))
    penalty = 1.+size/.36+pressure/.42+peak/.30
    ref = []
    bodies = [m.m.body(k).id for k in links]
    for j in np.argmin(abs(t[:,None]-times),axis=0):
        m.pose(q[j],obj[j],names,collisions=False)
        ref.append(m.d.xpos[bodies]@m.R.T+m.t)
    ref = np.array(ref)
    gap = ref-mean
    info = dict(times=times.tolist(),links=links,base=mean.tolist(),nominal=ref.tolist(),
                leading_cases=[r["data_sha256"] for r,_ in b["cases"]],sources=[
                    dict(job=v["root"],variant=v["variant"],cases=[r["data_sha256"] for r,_ in v["cases"]])
                    for v in data])

    def solve(retreat,hold,follow,stance,ridge=.03):
        acquiring = fade((times-close+.48)/.38)*fade((lift+.31-times)/.21)
        loaded = fade((times-lift-.05)/.75)
        desired = np.zeros_like(gap)
        # Make room between the legs and the grasp. Don't ask the body to
        # rise to the human height while support still needs a deep bend.
        desired[:,:3,:2] = retreat*gap[:,:3,:2]
        desired[:,:3,2] = .35*retreat*gap[:,:3,2]*loaded[:,None]
        goal = gap[:,3:]
        # Hold a successful acquisition pose. Pull the loaded wrist back
        # toward the reference after takeoff. Prevent a collapsing span.
        if len(sides)==2:
            span = goal.reshape(len(times),2,4,3).mean(axis=2)
            bias = (span-span.mean(1,keepdims=True))
            desired[:,3:] = stance*acquiring[:,None,None]*bias.repeat(4,axis=1)
        desired[:,3:] += follow*loaded[:,None,None]*goal
        weight = np.ones_like(gap)
        weight[:,0] *= 1.5
        weight[:,1:3] *= .46
        weight[:,3:] *= ((.48 + hold*acquiring + .4*loaded)/len(sides)**.5)[:,None,None]
        weight[:,3::4] *= 1.45
        goal = desired*weight
        sigma = np.linalg.norm((spread*weight).reshape(len(Y),-1),axis=1)
        coeff = weighted_correction(Y*weight,goal,sigma,penalty,ridge)
        before = float(np.linalg.norm(goal))
        after = float(np.linalg.norm(goal-np.tensordot(coeff,Y,axes=1)*weight))
        return np.tensordot(coeff,motion,axes=1), dict(retreat=retreat,hold=hold,follow=follow,
            stance=stance,ridge=ridge,predicted_ratio=after/max(before,1e-8),weights=coeff.tolist())
    return solve, info


def response_trials(bimanual):
    # Change distance and regularization separately. In a bilateral grasp
    # include a span-only change before mixing it with a balance correction.
    common = [(.65,5.,.15,0.,.026),(1.,5.,.24,0.,.026),
              (1.3,5.,.28,0.,.026),(1.7,5.,.38,0.,.026),
              (1.,2.,.15,0.,.018),(.6,3.,.0,0.,.075),
              (.0,5.,.70,0.,.023),(.87,4.,.82,0.,.023)]
    if bimanual:
        return common+[(s,3.,.32,k,.022) for s in (0.,.74) for k in (-.45,.52,1.)]
    return common+[(s,8.,.31,0.,r) for s in (.48,.85,1.3) for r in (.004,.081)]


def sections(reason, t, close, lift, end, names, active, idle, diff):
    """Keep the grip, separate the elbow and wrist from shoulder swing.

    Do not import another solution's ankle plan, torso or motor reference.
    An early reach and a loaded reroute need different blend intervals.
    Carry edits start after lift but can still affect earlier balance through
    the preview. Never infer repeatability from the nominal blend alone.
    """
    is_load = reason=="section_load"
    joint = idle if reason=="section_idle" else active
    shoulder, elbow, wrist = [np.array([u in n for n in names[:29]])&joint
                              for u in ("shoulder","elbow","wrist")]
    assert np.array_equal(shoulder|elbow|wrist,joint) and joint.any()
    if is_load:
        gate = fade((t-lift-.14)/.51)
        if end<t[-1]-.55:
            gate *= fade((end+.52-t)/.63)
    else:
        gate = fade((close-.08-t)/.43)
    groups = ((.24,0.,0.),(.51,0.,0.),(.82,0.,0.),(1.,0.,0.),
              (.48,.48,0.),(.78,.78,0.),(.94,.94,0.),(1.,1.,0.),
              (.88,.44,.88),(.88,.18,.48),(.41,.23,.65),
              (.0,.72,.52),(.0,.32,.87),(.0,.0,.86))
    assert abs(gate[:,None]*diff[:,joint]).max()>.001
    for i,(s,e,w) in enumerate(groups):
        scale = s*shoulder+e*elbow+w*wrist
        change = gate[:,None]*scale[None]*diff
        yield i,change,dict(role=reason,shoulder=s,elbow=e,wrist=w)


def propose(picks,refs,c,records,manifest,blocks,limits,registration=None):
    m = RegisteredModel(refs,c)
    t,q,obj,names = m.load()
    clip = c["clip"]
    sides = c["active_hands"]
    job,variant,reason,focus = picks[clip]
    b, = [v for v in blocks if v["root"]==job and v["variant"]==variant]
    control, = [v for v in blocks if v["root"]==job and v["variant"]=="control"]
    assert all(v["names"]==names for v in blocks)
    doc,prior = source(b)
    assert not any(prior.get("initial_xy_m",{}).get(variant,[]))
    assert variant not in prior.get("starting_stance",{})
    timing = measured_grip(records,manifest,c,t,obj)
    assert timing==prior["timing"]
    close,lift = [t[timing[k]] for k in ("closure_frame","first_lift_frame")]
    with np.load(records/(clip+".npz"),allow_pickle=False) as z:
        end = t[np.flatnonzero(z["carry"])[-1]]
    with np.load(refs/c["reference"],allow_pickle=False) as z:
        drive = z["finger_joint_positions"].astype(float)
        assert z["finger_joint_names"].tolist()==names[29:]==limits["names"]
    legs = [i for i,n in enumerate(names[:29]) if any(v in n for v in ("hip_","ankle_","knee_"))]
    hard = m.m.jnt_range[[m.m.joint(n).id for n in names]]
    cap = np.array([.199 if n.startswith("waist_") else .399 for n in names[:29]])
    lo = np.maximum(-cap,hard[:29,0]-q[:,7:36])
    hi = np.minimum(cap,hard[:29,1]-q[:,7:36])
    lower,upper = [np.array(limits[k]) for k in ("lower","upper")]
    base, hand = b["arms"].astype(float),b["hands"].astype(float)
    stage = "path" if reason in ("elbow","idle","borrow_reach","borrow_idle","sweep_elbow","sweep_free") else "route" if len(sides)==1 else "patch"
    header = dict(clip=clip,stage=stage,source=b["root"],source_variant=variant,reason=reason,
                  active_hands=sides,timing=timing,settle_time_s={},support_ik={},parameters={})
    result = {}
    def save(label,origin,a,h,params):
        key = leg_hash(a[:,legs])
        if "support_ik" in prior:
            proof = prior["support_ik"][origin]
        else:
            assert not a[:,legs].any()
            proof = dict(leg_sha256=key,max_position_mm=0.,max_rotation_rad=0.,
                         peak_virtual_translation_mm=0.,max_leg_change_rad=0.)
        assert key==proof["leg_sha256"]
        assert not a[:4].any() and not h[:31].any()
        assert np.isfinite(a).all() and np.isfinite(h).all()
        assert abs(a).max()<=.400001 and abs(h).max()<=.401
        assert (a>=lo-.0011).all() and (a<=hi+.0011).all()
        assert (drive+h>=hard[29:,0]-.00001).all() and (drive+h<=hard[29:,1]+.00001).all()
        header["support_ik"][label] = proof
        header["parameters"][label] = params
        if origin in prior.get("settle_time_s",{}):
            header["settle_time_s"][label] = prior["settle_time_s"][origin]
        result[label] = a,h
    save("control","control",control["arms"],control["hands"],None)
    save("parent",variant,base,hand,None)
    def store(i,d,dh,params):
        a = np.where(np.abs(d)>1.e-7,np.clip(base+d,lo,hi),base)
        floor,ceil = np.minimum(lower,drive+hand),np.maximum(upper,drive+hand)
        h = np.clip(drive+np.clip(hand+dh,-.399,.399),floor,ceil)-drive
        h = np.where(np.abs(dh)>1.e-7,h,hand)
        params.update(arm_max=float(abs(a-base).max()),motor_max=float(abs(h-hand).max()))
        save("sec%02d"%i,variant,a,h,params)

    if reason=="counter_drift":
        from .terminal_hold import counter_drift
        assert variant in prior["settle_time_s"] and end>=t[-1]-.04 and focus=="auto"
        query=np.asarray(prior["settle_time_s"][variant])
        similar=[b]
        for v in blocks:
            if (v is b or not np.array_equal(v["arms"],b["arms"]) or
                    not np.array_equal(v["hands"],b["hands"])):
                continue
            aux,meta=source(v)
            if (aux.get("initial_stance") or aux.get("initial_placement") or
                    not np.array_equal(meta.get("settle_time_s",{}).get(v["variant"]),query)):
                continue
            assert all(aux[k]==doc[k] for k in ("seed","physics_dt","observation_noise",
                                                 "manifest_sha256","assets_sha256","sonic_sha256"))
            similar.append(v)
        info,trials=counter_drift(m,c,t,q,names,similar,query,lo,hi,legs)
        header.update(stage="path",drift=info)
        for i,(params,d,clock) in enumerate(trials):
            store(i,d,0.,params)
            header["settle_time_s"]["sec%02d"%i]=clock.tolist()
        assert len(result)==16
        return result,names,header
    if reason=="timing":
        from .execution_refinement import hold_clock
        header.update(source_cases=[r["data_sha256"] for r,e in b["cases"]])
        if focus=="settle":
            query = np.asarray(prior["settle_time_s"][variant])
            stop = t[-1]-t[np.flatnonzero(abs(query-query[-1])<1.e-7)[0]]
            anchor = t[-1]-query[-1]
            header["stage"] = "path"
            # Sweep the end pose separately from the time allowed to settle.
            # The physical episode and reference always end on the old clock.
            for i,(dq,da) in enumerate(((0.,-.15),(0.,-.09),(0.,-.04),
                    (0.,.04),(0.,.09),(0.,.15),(-.13,-.066),(-.13,0.),(-.13,.085),
                    (.11,-.07),(.11,0.),(.11,.079),(.17,-.02),(.17,.135))):
                quiet = min(t[-1]-lift-.62,stop+dq)
                hold = np.clip(anchor+da,.045,quiet-.01)
                grid = hold_clock(t,lift,quiet,hold)
                assert not base[t>=lift-.04,:][:,legs].any()
                assert np.max(abs(grid-query))>.001
                store(i,0.,0.,dict(quiet_s=float(quiet),anchor_s=float(hold)))
                header["settle_time_s"]["sec%02d"%i] = grid.tolist()
        else:
            # Vary the phase of the arm motion relative to the body. Do
            # not move object release, hip trajectory or the finger clock.
            assert focus in ("rise","grip") and not prior["settle_time_s"].get(variant)
            cols = [k for k,x in enumerate(names[:29])
                    if any(x.startswith(s+"_") for s in sides)
                    and any(w in x for w in ("shoulder","wrist","elbow"))]
            path = q[:,7+np.array(cols)] + base[:,cols]
            active = fade((end+.60-t)/.72) if end<t[-1]-.6 else np.ones(len(t))
            for i,amt in enumerate((-.19,-.12,-.075,-.04,.04,.075,.12,.19,
                                    -.135,-.069,-.032,.033,.07,.135)):
                onset = lift if focus=="rise" else close-.89
                if i>=8:
                    onset += .59
                envelope = fade((t-onset)/.47)*active
                if focus=="grip":
                    envelope *= fade((lift+1.07-t)/.77)
                read = t+amt*envelope
                assert np.min(np.diff(read))>0.
                d = np.zeros_like(base)
                d[:,cols] = np.stack([np.interp(read,t,x) for x in path.T],axis=1)-path
                store(i,d,0.,dict(onset_s=float(onset),advance_s=amt))
        assert len(result)==16
        return result,names,header
    if reason.startswith("sweep_"):
        from .swept_correction import changes
        if reason=="sweep_load":
            assert not prior.get("settle_time_s",{}).get(variant)
        info, trials = changes(reason,refs,c,m,names,b,t,close,lift,end)
        header["sweep"] = info
        for i,(params,d) in enumerate(trials):
            store(i,d,0.,params)
        assert len(result)==8
        return result,names,header
    if reason in ("reacquire","measure_again","align","interpolate") or reason.startswith(("borrow_","section_")):
        # Keep the reliable grasp and the body clock from one source.
        # Import only the tested segment from a second free execution.
        other,option = focus.split("/")
        donor, = [v for v in blocks if v["root"]==other and v["variant"]==option]
        aux,meta = source(donor)
        assert all(aux[k]==doc[k] for k in ("seed","physics_dt","checkpoints","observation_noise",
                                           "manifest_sha256","assets_sha256","sonic_sha256"))
        assert not any(meta.get("initial_xy_m",{}).get(option,[]))
        assert option not in meta.get("starting_stance",{})
        assert timing==meta["timing"]
        shared_support = np.array_equal(base[:,legs],donor["arms"][:,legs])
        if reason in ("align","interpolate"):
            from .recover_grasp import align,interpolate
            source_cases=[r["data_sha256"] for r,e in b["cases"]]
            other_cases=[r["data_sha256"] for r,e in donor["cases"]]
            header.update(other_job=other,other_variant=option,
                          source_cases=source_cases,other_cases=other_cases)
            assert min(len(source_cases),len(other_cases))>=2
            assert sum(bool(e["full_event"]) for r,e in donor["cases"])>=2
            if reason=="interpolate":
                assert shared_support and sum(bool(e["full_event"]) for r,e in b["cases"])>=2
                clocks=prior["settle_time_s"][variant],meta["settle_time_s"][option]
                header["stage"]="path"
                for i,(change,curl,params,clock) in enumerate(interpolate(b,donor,clocks,t,lift,legs)):
                    store(i,change,curl,params)
                    header["settle_time_s"]["sec%02d"%i]=clock
            else:
                from .support_margin import stance_evidence
                assert registration is not None and variant not in prior["settle_time_s"]
                assert option not in meta["settle_time_s"]
                evidence=stance_evidence(registration,manifest,clip)
                assert evidence and len({v["job"] for v in evidence["arm_only"]})>=2
                links=[s+"_hand_"+link+"_link" for s in sides for link in ("thumb_2","index_1","middle_1")]
                links+=["left_ankle_roll_link","right_ankle_roll_link"]
                times=t[(t>=close-.10)&(t<=min(lift,close+.21))]
                both=[(observe(v,report,links,times),v) for v,report in ((b,doc),(donor,aux))]
                info,trials=align(links,sides,*both,close,t,lift,end,names,legs)
                evidence.update(info,fixed_world_target=True,origin_height_unchanged=True)
                header.update(placement_evidence=evidence)
                for i,(change,curl,params) in enumerate(trials):
                    store(i,change,curl,params)
            if registration is not None:
                header["initial_xy_m"]={k:(v or {}).get("translation_m",[0.,0.])
                                         for k,v in header["parameters"].items()}
            assert len(result)==16
            return result,names,header
        if reason in ("reacquire","measure_again"):
            from .recover_grasp import proposals
            assert not prior["settle_time_s"].get(variant)
            assert not meta["settle_time_s"].get(option)
            with np.load(records/(clip+".npz"),allow_pickle=False) as z:
                record=dict(z)
            header.update(other_job=other,other_variant=option,
                          source_cases=[r["data_sha256"] for r,e in b["cases"]],
                          other_cases=[r["data_sha256"] for r,e in donor["cases"]])
            args=(m,c,t,q,obj,names,record,b,donor,close,lift,end,lo,hi)
            if reason=="measure_again":
                from .measured_reach import corrections
                assert not prior.get("settle_time_s") and not prior.get("initial_xy_m")
                assert not prior.get("starting_stance")
                info,trials=corrections(*args,blocks,doc,observe)
            else:
                info,trials=proposals(*args)
            header["reacquisition"]=info
            for i,(params,d) in enumerate(trials):
                assert not d[:,legs].any()
                store(i,d,0.,params)
            assert len(result)==16
            return result,names,header
        assert shared_support or reason in ("section_load","borrow_loaded_arm")
        diff = donor["arms"]-base
        active = np.array([any(n.startswith(s+"_") for s in sides)
                           and any(k in n for k in ("wrist","shoulder","elbow")) for n in names[:29]])
        idle = np.array([any(k in n for k in ("wrist","shoulder","elbow")) for n in names[:29]]) & ~active
        header.update(other_job=other,other_variant=option,source_cases=[r["data_sha256"] for r,e in b["cases"]],
                      other_cases=[r["data_sha256"] for r,e in donor["cases"]])
        if reason.startswith("section_"):
            assert reason in ("section_idle","section_load","section_elbow")
            assert not prior.get("settle_time_s",{}).get(variant) or reason!="section_load"
            header.update(shared_support=shared_support,stage="path" if reason!="section_load" else stage)
            for i,d,params in sections(reason,t,close,lift,end,names,active,idle,diff):
                assert not d[:,legs].any()
                store(i,d,0.,params)
            assert len(result)==16
            return result,names,header
        if reason=="borrow_steady":
            # Transfer a stable carry from a trial that failed earlier
            # clearance. Preserve the collision-free approach, idle arm,
            # lower body and body clock. Independently test removing the
            # small motor drift at the end. Never delay an intended release.
            from .grip_settling import tail_error
            assert end>=t[-1]-.04 and t[-1]>lift+1.1
            assert variant in prior["settle_time_s"] and option in meta["settle_time_s"]
            header["stage"] = "path"
            header["observed_tail"] = {}
            for source_name,seq in (("parent",b),("donor",donor)):
                corr = [tail_error(load_episode(seq["path"],r)) for r,_ in seq["cases"]
                        if r["complete_episode"] and r["end_mechanism"] and r["carry_joint"]>.7]
                assert corr, (clip,source_name,"no retained carry")
                header["observed_tail"][source_name] = corr
            target = np.where(active,diff,0.)*fade((t-lift-.03)/.36)[:,None]
            assert abs(target).max()>.0001
            finger = np.array([any(n.startswith(s+"_") for s in sides) for n in names[29:]])
            command = drive+hand
            stop = max(lift+.27,t[-1]-1.12)
            anchor = command[np.argmin(abs(t-stop))]
            freeze = np.where(finger,anchor-command,0.)*fade((t-stop)/.41)[:,None]
            assert not freeze[t<=lift].any()
            for i,(gain,steady) in enumerate(((.5,0.),(1.,0.),(1.32,0.),(0.,1.),(.5,1.),(1.,1.))):
                store(i,gain*target,steady*freeze,dict(arm_fraction=gain,steady=bool(steady),
                      motor_anchor_s=float(stop),role=reason))
        elif reason in ("borrow_reach","borrow_idle"):
            assert len(sides)==1
            cols = idle if reason=="borrow_idle" else active
            target = np.where(cols,diff,0.)
            assert np.max(abs(target[t<close]))>.001
            # Keep the original successful carry. Fade out before closure.
            # Lookahead can still change balance, so verify all four repeats.
            gains = (.77,.91,1.,1.07,1.16,1.28) if reason=="borrow_idle" else (.74,1.,1.18,1.42,1.65,1.91)
            for i,gain in enumerate(gains):
                taper = fade((close-t)/.43)
                store(i,gain*target*taper[:,None],0.,dict(gain=gain,role=reason))
        else:
            assert reason in ("borrow_carry","borrow_loaded_arm") and not prior["settle_time_s"].get(variant)
            assert not meta["settle_time_s"].get(option)
            header["shared_support"] = shared_support
            target = np.where(active,diff,0.)
            assert np.max(abs(target[t>=lift]))>.001
            for i,(delay,gain) in enumerate(((.01,.29),(.01,.62),(.01,1.),(.53,.5),(.53,.98),(.27,1.28))):
                mask = fade((t-lift-delay)/.48)
                if end<t[-1]-.5:
                    mask *= fade((end+.55-t)/.6)
                store(i,gain*target*mask[:,None],0.,dict(gain=gain,delay_s=delay,role=reason))
        assert len(result)==8
        return result,names,header
    if reason=="elbow":
        # A broad high arc passed clearance but the arm abducted more than
        # the source in the synchronized approach. Reduce only that excursion.
        for i,k in enumerate((.035,.065,.10,.152,.214,.28,.40)*2):
            gates = fade((t-(float(focus)-.82))/.55)*fade((float(focus)+1.20-t)/.72)
            chosen = [names.index(s+"_shoulder_"+v+"_joint") for s in sides
                      for v in (("roll",) if i<7 else ("roll","yaw"))]
            d = np.zeros_like(base)
            d[:,chosen] = -k*gates[:,None]*base[:,chosen]
            store(i,d,0.,dict(elbow_gate_s=float(focus),reduce=k,joints=chosen))
    elif reason=="idle":
        # Do not extrapolate wrist rotation or disturb the other arm.
        # Test bending the free index across its two joints, separately
        # from spreading the adjacent finger. The active hand is unedited.
        side, = {"left","right"}-set(sides)
        idx = [names[29:].index(side+"_hand_"+v+"_joint") for v in
               ("index_0","index_1","middle_0","middle_1")]
        for i,(curl,tip,other,width) in enumerate([
                (k,k,0.,1.) for k in (.09,.15,.23,.31,.39)] + [
                (k,.39,0.,.97) for k in (.13,.20,.285,.34)] + [
                (.36,.22,.09,1.),(.39,.37,.16,1.),(.39,.39,.08,1.35),
                (.385,.16,0.,1.37),(.23,.36,0.,1.5)]):
            u = float(focus)
            gate = fade((t-u+width)/(.62*width))*fade((u+.75-t)/.49)
            gate[:31] = 0.
            dh = np.zeros_like(hand)
            dh[:,idx] = gate[:,None]*np.array([curl,tip,other,other])*(-1 if side=="left" else 1)
            store(i,0.,dh,dict(side=side,peak_s=u,curl=curl,tip=tip,other=other,width=width))

    else:
        assert reason=="approach" and not prior.get("settle_time_s",{}).get(variant)
        solve,header["evidence"] = identify(m,t,q,obj,names,c,blocks,b,doc,legs,close,lift,end)
        for i,options in enumerate(response_trials(len(sides)==2)):
            d,report = solve(*options)
            store(i,d,0.,report)
    assert len(result)==16
    return result,names,header


def main(assets,records,output,history,pick,seed,registration=None):
    picks = {c:rest for c,*rest in pick}
    assert len(picks)==len(pick)==6
    transfer = {v[2].startswith(("borrow_","sweep_")) for v in picks.values()}
    assert len(transfer)==1
    if registration:
        assert {v[2] for v in picks.values()}<= {"interpolate","align"}
    def recipe(*args):
        return propose(picks,*args,registration=registration)
    run_proposals(assets,records,history,output,seed,recipe,__doc__,
                  pairs=2 if True in transfer else 1,early_ramp=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("assets","records","output"):
        parser.add_argument(k,type=Path)
    parser.add_argument("--history",nargs=2,type=Path,action="append",required=True)
    parser.add_argument("--pick",nargs=5,action="append",required=True,
                        metavar=("CLIP","JOB","VARIANT","REASON","TIME_OR_DONOR"))
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--registration",type=Path,help="Initial placement job with verified prior arm failures")
    main(**vars(parser.parse_args()))
