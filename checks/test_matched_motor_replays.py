import copy
from cluster.motion_pipeline.prepare_matched_motor_replays import matched_schedule


def test_only_selected_slot_changes_and_baseline_brackets_remain_exact():
    baseline=dict(label='source',parameters=[0.]*8,playback_rate=1.,ramp=False)
    bank=[]
    for sha in ['original','changed']:
        p=copy.deepcopy(baseline);p['finger_reference_variants']={'clip06':dict(path='x',sha256=sha)};bank.append(p)
    rows=matched_schedule(baseline,1,bank,[0,1,0],32,'clip06','original')
    assert len(rows)==3 and all(len(v)==32 for v in rows)
    assert not rows[0][1].get('finger_reference_variants') and not rows[2][1].get('finger_reference_variants')
    assert rows[1][1]['finger_reference_variants']['clip06']['sha256']=='changed'
    for slot in range(32):
        if slot!=1:assert rows[0][slot]==rows[1][slot]==rows[2][slot]
    assert 'finger_reference_variants' not in baseline


def test_single_fresh_proposal_retains_other_physical_slots():
    baseline=dict(label='source',parameters=[0.]*8,playback_rate=1.,ramp=False)
    p=copy.deepcopy(baseline);p['finger_reference_variants']={'clip06':dict(path='x',sha256='changed')}
    rows=matched_schedule(baseline,1,[p],[0],32,'clip06','original')
    assert len(rows)==1 and rows[0][1]['finger_reference_variants']['clip06']['sha256']=='changed'
    assert all(not v.get('finger_reference_variants') for i,v in enumerate(rows[0]) if i!=1)
