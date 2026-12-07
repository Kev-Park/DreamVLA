"""Transport an audited hand correction through parametric dual-quaternion skinning.

Unpose its displacement into the rest template; retain the cached skeleton,
skinning weights, body parameters and object track. This avoids reusing offsets
from a different finger articulation. All new motions still require audits.
"""
import argparse,json,os,shutil,sys
from pathlib import Path
import numpy as np,torch
from demo_human_surface import load_surface

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('template',type=Path);p.add_argument('correction',type=Path);p.add_argument('sequence',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
src=a.source.resolve();template=a.template.resolve();dst=a.destination.resolve();assert not dst.exists()
settings=json.loads((src/'human_surface_settings.json').read_text());assert settings['skinning']=='dual_quaternion' and not settings['pose_correctives']
torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite,batch_rigid_transform_v2
from pytorch3d.transforms import axis_angle_to_matrix,matrix_to_quaternion,quaternion_to_matrix
model=load_surface(SmplxLite().eval(),src);h=np.load(template/'human_parameters.npz');correction=np.load(a.correction);seq=np.load(a.sequence);f=int(correction['source_frame'])
params={k:torch.tensor(h['incam_'+k][f:f+1]) for k in ['body_pose','betas','global_orient','transl']};other=torch.tensor(h['incam_other_pose'][f:f+1]);model.other_default_pose=other
assert np.array_equal(model.faces,correction['faces']) and np.array_equal(model.faces,seq['faces'])
with torch.no_grad():
    before=model(**params)[0];skeleton=model.get_skeleton(params['betas']).clone()
    np.testing.assert_allclose(before.numpy(),correction['reference_vertices'],atol=1e-6,rtol=0)
    full=torch.cat([params['global_orient'],params['body_pose'],other],-1);rot=axis_angle_to_matrix(full.reshape(-1,55,3));transforms=batch_rigid_transform_v2(rot,skeleton,model.parents)[1];real=matrix_to_quaternion(transforms[...,:3,:3]);dominant=model.lbs_weights.argmax(1)
    sign=torch.where(torch.einsum('bvk,bjk->bvj',real[:,dominant],real)<0,-1.,1.);qr=torch.einsum('bvj,bjk->bvk',sign*model.lbs_weights[None],real);qr=qr/qr.norm(dim=-1,keepdim=True).clamp_min(1e-8);vertex_rotation=quaternion_to_matrix(qr)[0]
    hand_weight=model.lbs_weights[:,21]+model.lbs_weights[:,40:].sum(1);blend=((hand_weight-.2)/.6).clamp(0,1)
    displacement=torch.tensor(correction['offset'],dtype=torch.float32)*blend[:,None]
    rest_shift=torch.einsum('vi,vij->vj',displacement,vertex_rotation)
    model.v_template=model.v_template+rest_shift
    after=model(**params)[0]
    torch.testing.assert_close(after-before,displacement,atol=1e-6,rtol=0)
    assert torch.equal(model.get_skeleton(params['betas']),skeleton)
dst.mkdir(parents=True)
data=dict(np.load(src/'human_surface_model.npz'));data['v_template']=model.v_template.numpy();np.savez(dst/'human_surface_model.npz',**data)
def clone(donor,folder):
    folder.mkdir(parents=True)
    for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json','manual_path_edits.json','human_surface_settings.json']:
        if (donor/name).exists():shutil.copy2(donor/name,folder/name)
    (folder/'environment').symlink_to((donor/'environment').resolve(),target_is_directory=True)
    (folder/'human_surface_model.npz').symlink_to(dst/'human_surface_model.npz')
    if (donor.parent/'shared_scene.json').exists():shutil.copy2(donor.parent/'shared_scene.json',folder.parent/'shared_scene.json')
clone(src,dst/'source/clip03');clone(template,dst/'template/clip03')
residual=correction['reference_vertices']+correction['offset']-after.numpy()
np.savez(dst/'template/clip03/surface_corrective.npz',reference_vertices=after.numpy(),offset=residual,faces=model.faces,source_frame=f)
np.savez(dst/'surface_sequence.npz',frames=seq['frames'],faces=seq['faces'],offsets=seq['offsets']*(1-blend.numpy())[None,:,None])
report=dict(candidate_only=True,source=str(src),template=str(template),frame=f,maximum_rest_shift_m=float(rest_shift.norm(dim=1).max()),maximum_template_reproduction_error_m=float((after-before-displacement).norm(dim=1).max()),skeleton_unchanged=True,weights_and_pose_parameters_unchanged=True,not_a_posed_mesh_replacement=True,hand_correction_transported_by_skinning=True,independent_full_motion_audits_required=True)
(dst/'hand_transport_receipt.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
