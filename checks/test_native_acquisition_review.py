"""An acquisition review must retain preload and bind each parent's own assets."""
import hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def test_exact_parent_and_candidate_keep_negative_native_time(tmp_path):
    searches=[]
    for label in ['parent','candidate']:
        folder=tmp_path/label;folder.mkdir();refs=folder/'refs';refs.mkdir()
        clip=dict(clip='clip05',contact_interval=[3,9],kinematic_calibration={'label':label})
        (refs/'manifest.json').write_text(json.dumps({'clips':[clip]}))
        assets=folder/'bundle.json';assets.write_text(json.dumps({'reference_dir':str(refs)}))
        state=folder/'exact.npz';time=np.array([-1.5,-.5,0.,1.])
        np.savez(state,time=time,qpos=np.ones((4,50)),object_pose_wxyz=np.ones((4,7)),joint_names=np.array(['j']))
        case=dict(clip='clip05',data=state.name,data_sha256=sha(state))
        report=dict(complete=True,search_complete=True,assets_path=str(assets),assets_sha256=sha(assets),cases=[],baseline_cases=[],acquisition_cases=[case])
        (folder/'report.json').write_text(json.dumps(report));searches.append(folder)
    script=Path(__file__).resolve().parents[1]/'cluster/motion_pipeline/prepare_native_search_review.py'
    output=tmp_path/'review'
    subprocess.run([sys.executable,'-m','cluster.motion_pipeline.prepare_native_search_review','--search',str(searches[1]),'--references',str(searches[1]/'refs'),'--parent-search',str(searches[0]),'--case-data','exact.npz','--parent-case-data','exact.npz','--clips','5','--output',str(output)],cwd=script.parents[2],check=True)
    cases=json.loads((output/'report.json').read_text())['cases']
    assert len(cases)==2
    for case,search in zip(cases,searches):
        assert case['raw_time_origin_s']==-1.5 and case['frames']==4
        assert Path(case['reference_dir'])==(search/'refs').resolve()
        assert case['reference_manifest_sha256']==sha(search/'refs/manifest.json')
        with np.load(output/case['data']) as z:np.testing.assert_allclose(z['time'],[0.,1.,1.5,2.5])
