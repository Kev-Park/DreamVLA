"""Bounded, measured-contact proposals for full-motion native hand refinement.

Rank finger chains by their actual SDK contact separation, then test bounded
load targets after grasp acquisition. Preserve body, scene, independent
object evidence and source timing. These are diagnostic motor-reference data,
not policy actions or accepted motion; freeze and replay any selected result.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest


def smooth(x):
    x=np.clip(x,0.,1.);return x*x*x*(10+x*(-15+6*x))


def bounded_local_offset(base,columns,signs,amount,weight,lower,upper):
    """Clamp edited command entries only; preserve the rest of the waveform."""
    values=base.copy()
    if amount==0:return values
    take=weight>0
    for col,sign in zip(columns,signs):
        effective=np.clip(base[take,col],lower[col],upper[col])
        values[take,col]=np.clip(effective+sign*amount*weight[take],lower[col],upper[col])
    return values


def bounded_local_load(base,columns,target,weight,lower,upper):
    """Change selected effective drives only; retain all untouched overdrive."""
    result=base.copy();take=weight>0
    for col in columns:
        start=np.clip(base[take,col],lower[col],upper[col])
        want=np.clip(target[take,col],lower[col],upper[col])
        result[take,col]=start+weight[take]*(want-start)
    return result


def main(release_only=False,acquisition_only=False):
    assert not (release_only and acquisition_only)
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['probe','audit','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True);a=p.parse_args()
    raw=json.loads((a.probe/'report.json').read_text());assert raw['complete']
    case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data']==a.case_data]
    trace=a.probe/case['data'];assert digest(trace)==case['data_sha256']
    audit=json.loads(a.audit.read_text());assert audit['task_motion_screen_passed'] and audit['raw_data_sha256']==digest(trace)
    bundle=json.loads(Path(raw['assets_path']).read_text());assert digest(Path(raw['assets_path']))==raw['assets_sha256']
    a.output.mkdir(parents=True,exist_ok=False);refs=Path(bundle['reference_dir'])
    manifest=json.loads((refs/'manifest.json').read_text());assert digest(refs/'manifest.json')==raw['reference_manifest_sha256'];c=next(v for v in manifest['clips'] if v['clip']==a.clip)
    assert digest(refs/c['reference'])==c['reference_sha256']==case['reference_sha256']
    with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
    t=data['time'];base=data['finger_joint_positions'];names=data['finger_joint_names'].tolist()
    with np.load(trace) as z:
        separation=np.maximum(0.,-z['native_contact_min_separation']);clock=z['time'].copy()
        physical=np.stack([np.interp(t,clock,z['qpos'][:,36+j]) for j in range(14)],-1)
        torque=np.stack([np.interp(t,clock,z['finger_torque'][:,j]) for j in range(14)],-1)
    chains={}
    for j,name in enumerate(raw['robot_contact_filter_bodies']):
        if '_hand_' not in name:continue
        side,digit=name.split('_hand_');digit=digit.split('_')[0]
        if side not in c['active_hands']:continue
        key=side+'_hand_'+digit
        if key not in chains:chains[key]=np.zeros(len(clock))
        chains[key]=np.maximum(chains[key],separation[:,j])
    with np.load(a.audit.parent/'support_contact_masks.npz') as z:carry=z['unsupported_carry'].copy()
    assert carry.shape==clock.shape and carry.any()
    acquisition_anchor=None
    if acquisition_only:
        acquisition_anchor=float(c['retained_native_grasp']['anchor_time_s'])
        anchor=int(np.argmin(abs(clock-acquisition_anchor)));assert abs(clock[anchor]-acquisition_anchor)<1e-6
        with np.load(a.audit.parent/'support_contact_masks.npz') as z:
            assert not z['actual_support'][anchor] and z['required_hand_contact'][anchor] and z['object_error_m'][anchor]<.05
        assert max(v[anchor] for v in chains.values())<=.003,'Acquisition relief must finish at a measured clear loaded grasp'
        ranking_mask=clock<acquisition_anchor
    else:ranking_mask=np.ones(len(clock),dtype=bool)
    # Placement and opening can contain the worst intersection even when the
    # unsupported carry is relatively clear. Rank the complete recorded task,
    # rather than silently omitting the offending release finger.
    selected=sorted(chains,key=lambda k:chains[k][ranking_mask].max(),reverse=True)[:2]
    # These two proximal flexion coordinates provide the largest opening lever.
    # Thumb opposition is not altered by this experiment.
    assert not selected[0].endswith('thumb'),selected[0]
    # Resolve the worst digit's two flexion coordinates before spreading
    # changes across another loaded hand. This also permits distal relief when
    # the proximal command already sits at its open soft limit.
    selected=[selected[0],selected[0]]
    columns=[names.index(selected[0]+'_0_joint'),names.index(selected[0]+'_1_joint')]
    signs=np.array([1. if k.startswith('left') else -1. for k in selected])
    with np.load(a.audit.parent/'support_contact_masks.npz') as z:
        ok=z['unsupported_carry']&~z['actual_support']&z['required_hand_contact']&(z['object_error_m']<.05)
        interval=max(1,int(round(.1/np.median(np.diff(z['time'])))))
        first=next(i for i in range(len(ok)-interval) if ok[i:i+interval].all())
        transfer=float(z['time'][first])
    neutral=c.get('contact_release_evidence',{}).get('neutral_return_frame',len(t)+15)/30
    bad=(np.maximum.reduce([chains[key] for key in selected])>.003)&ranking_mask
    first_unsafe=float(clock[np.flatnonzero(bad)[0]]) if bad.any() else None
    from .refinement_evidence import known_upper_body_fault_time
    controlled_fault=known_upper_body_fault_time(first_unsafe,audit) if not acquisition_only and not release_only else first_unsafe
    correction_start=max(transfer,(controlled_fault-.5) if controlled_fault is not None else transfer)
    preserved_anchor=0. if acquisition_only or release_only else float(c.get('retained_native_grasp',{}).get('anchor_time_s',transfer))
    correction_end=None
    if acquisition_only:
        assert first_unsafe is not None,'No acquisition digit contact to repair'
        correction_start=max(0.,first_unsafe-.25)
        correction_end=min(acquisition_anchor,float(clock[np.flatnonzero(bad)[-1]])+.5)
        assert correction_end-correction_start>.3
    records=[];profiles=[];bank=a.output/'motor_references';bank.mkdir()
    recipes=[(0. if release_only else None,'both',0.)]
    recipes.extend((amount,mode,lead) for lead in ([0.,.2] if release_only else [0.,.4]) for mode in ['both','first','second'] for amount in ([.01,.03,.06,.12,.24] if release_only else [0.,.25,.5,.75,1.]))
    release_start=c['contact_release_evidence']['finger_opening_interval_frames'][0]/30 if release_only else None
    assert len(recipes)==31
    # Keep the 32-profile/192-scene layout, including an identical baseline in
    # the source trial's original slot. Layout-dependent contact numerics must
    # not be confused with a command-refinement effect.
    baseline_slot=int(case['env_id'])//len(manifest['clips'])
    assert 0<=baseline_slot<32
    recipes.insert(baseline_slot,recipes[0])
    limits=raw['finger_target_limits_rad'];lower=np.array(limits['lower']);upper=np.array(limits['upper'])
    gains=raw['finger_gains'];kp=np.array(gains['joint_stiffness']);kd=np.array(gains['joint_damping'])
    for value in [kp,kd]:np.testing.assert_allclose(value,np.tile(value[0],(len(value),1)))
    kp,kd=kp[0],kd[0];assert (kp>0).all()
    velocity_compensation=np.gradient(physical,t,axis=0)*(kd/kp)
    for i,(amount,mode,lead) in enumerate(recipes):
        onset=release_start-lead if release_only else max(0. if acquisition_only else max(transfer,preserved_anchor),correction_start-lead)
        weight=smooth((t-onset)/(.18 if release_only or acquisition_only else .5))*(1-smooth((t-neutral)/.35))
        if acquisition_only:weight*=1-smooth((t-(correction_end-.2))/.2)
        active=[0,1] if mode=='both' else [0 if mode=='first' else 1]
        chosen=[columns[j] for j in active]
        if release_only:values=bounded_local_offset(base,chosen,signs[active],amount,weight,lower,upper)
        elif amount is None:values=base.copy()
        else:values=bounded_local_load(base,chosen,physical+velocity_compensation+amount*torque/kp,weight,lower,upper)
        np.testing.assert_array_equal(values[t<=onset],base[t<=onset])
        if acquisition_only:np.testing.assert_array_equal(values[t>=correction_end],base[t>=correction_end])
        untouched=[j for j in range(14) if j not in [columns[k] for k in active]]
        np.testing.assert_array_equal(values[:,untouched],base[:,untouched])
        if i==0:path=(refs/c['reference']).resolve()
        else:
            path=bank/f'variant{i}.npz';np.savez(path,time=t,finger_joint_positions=values,finger_joint_names=np.array(names))
        label=(f'open_{amount}' if release_only else 'unchanged' if amount is None else f'load_fraction_{amount}')+f'_{mode}_lead{lead}'
        spec=dict(path=str(path.resolve()),sha256=digest(path),label=label)
        profile=copy.deepcopy(case['profile']);profile.update(label=spec['label'],parameters=[0.]*8,finger_reference_variants={a.clip:spec},per_clip={v['clip']:(case['profile']['parameters'] if v['clip']==a.clip else [0.]*8) for v in manifest['clips']});profiles.append(profile)
        records.append(dict(profile=i,opening_offset_rad=amount if release_only else None,source_torque_fraction=amount if not release_only else None,unchanged_baseline=amount is None if not release_only else amount==0.,chains=[selected[j] for j in active],lead_s=lead,reference=spec))
    bundle['pickup_probe']=dict(profiles=profiles,search_rounds=1)
    (a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
    evidence=dict(method=__doc__,release_only=release_only,command_joint_names=[names[j] for j in columns],release_onset_s=release_start,preserves_all_commands_before_s=(release_start-.2) if release_only else None,source_case_sha256=digest(trace),source_audit_sha256=digest(a.audit),selected_chains=selected,chain_ranking_scope='Complete acquisition, carry, placement and release SDK separation',chain_peak_native_depth_m={k:float(v.max()) for k,v in chains.items()},load_transfer_s=transfer,variants=records,body_scene_object_and_clock_unchanged=True,requires_materialization_and_zero_residual_replay=True)
    evidence.update(first_selected_chain_native_limit_violation_s=first_unsafe,post_acquisition_correction_start_s=correction_start,all_unchanged_motor_entries_preserved_bitwise=True,unchanged_source_trial_baseline_slot=baseline_slot,offsets_relative_to_native_clamped_baseline=True)
    evidence.update(first_known_upper_body_contact_fault_s=controlled_fault,source_grasp_motor_prefix_preserved_until_s=preserved_anchor)
    if not release_only:evidence.update(proposal='Selected physical finger pose plus measured damping compensation and a fraction of source applied torque/stiffness. Other drives remain original. Applied torque is an estimate; no force-control or inverse-dynamics certificate.',source_stiffness=kp.tolist(),source_damping=kd.tolist(),maximum_original_effective_motor_minus_physical_rad=float(abs(np.clip(base,lower,upper)-physical).max()))
    if acquisition_only:evidence.update(acquisition_only=True,measured_clear_grasp_anchor_s=acquisition_anchor,all_original_commands_restored_from_s=correction_end,chain_ranking_scope='Acquisition prefix only; later SDK faults are excluded from selection',scope='Transient drive reference relief before an observed loaded grasp. Full subsequent motor schedule, body, object and scene fixed. No physical qualification inherited.')
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence),indent=2))
    print('MEASURED_CONTACT_COMMAND_BANK',a.clip,selected,transfer,len(profiles),flush=True)


if __name__=='__main__':main()
