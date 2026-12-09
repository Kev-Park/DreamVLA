"""Small non-grasping-arm pose correction; all-surface audits remain mandatory."""
import argparse,json,os,sys,hashlib
from pathlib import Path
import numpy as np
import torch
import mujoco
from demo_human_surface import load_surface
from demo_human_scene_clearance import scene_violation

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('correction',type=Path);p.add_argument('destination',type=Path);p.add_argument('--seed-candidate',type=Path);a=p.parse_args()
src=a.source.resolve();out=a.destination.resolve();correction=dict(np.load(a.correction));frame=int(correction['source_frame'])
out.mkdir(parents=True,exist_ok=False)
for item in src.iterdir():
    if item.name in {'human_parameters.npz','surface_corrective.npz','free_arm_clearance_receipt.json'} or item.name.endswith('_audit.json'):continue
    (out/item.name).symlink_to(item.resolve(),target_is_directory=item.is_dir())
h=dict(np.load(src/'human_parameters.npz'));meta=json.loads((src/'retarget_receipt.json').read_text())
torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model=load_surface(SmplxLite().eval(),src);t=lambda x:torch.tensor(np.asarray(x),dtype=torch.float32)
model.other_default_pose=t(h['incam_other_pose'][frame:frame+1])
params={k:t(h['incam_'+k][frame:frame+1]) for k in ['body_pose','betas','global_orient','transl']}
with torch.no_grad():initial=model(**params)[0]
if not np.allclose(initial.numpy(),correction['reference_vertices'],atol=1e-6,rtol=0):raise ValueError('Source pose mismatch')
labels=model.lbs_weights.argmax(1);mask=torch.isin(labels,torch.tensor([13,16,18,20,*range(25,40)]));ids=torch.where(mask)[0]
faces=torch.tensor(model.faces.astype(np.int64));selected=faces[mask[faces].any(-1)]
R=t(meta['camera_to_robotworld_rotation']);scale=meta['human_to_robot_scale'];C=t(meta['camera_position']);offset=t(correction['offset'])
m=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));state=mujoco.MjData(m);mujoco.mj_forward(m,state)
boxes=[]
for g in range(m.ngeom):
    if not m.geom_contype[g] or m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_BOX:continue
    body=int(m.geom_bodyid[g]);fixed=True
    while body:
        if m.body_jntnum[body] or m.body_mocapid[body]>=0:fixed=False;break
        body=int(m.body_parentid[body])
    if fixed:boxes.append((t(state.geom_xpos[g]),t(state.geom_xmat[g].reshape(3,3)),t(m.geom_size[g])))
indices=torch.tensor([3*(j-1)+k for j in [13,16,18,20] for k in range(3)])
delta=torch.zeros(12,requires_grad=True);seed_receipt=None
if a.seed_candidate:
    seed=a.seed_candidate.resolve()
    self_a=json.loads((seed/'human_self_intersection_audit.json').read_text());scene_a=json.loads((seed/'human_scene_mesh_audit.json').read_text());contact_a=json.loads((seed/'human_grasp_contact_audit.json').read_text())
    seed_scene=Path(scene_a['source_folder'])
    for name in ['object_motion.npz','retarget_receipt.json']:
        if (seed_scene/name).read_bytes()!=(src/name).read_bytes():raise ValueError('Seed object route or calibration differs')
    for name,expected in scene_a['input_sha256'].items():
        if hashlib.sha256((seed_scene/name).read_bytes()).hexdigest()!=expected:raise ValueError('Audited seed files changed')
    if self_a['frames_with_intersections'] or scene_a['worst'] or scene_a['triangle_box_interior_overlaps'] or scene_a['triangle_cylinder_interior_overlaps'] or not contact_a['contact_geometry_pass']:raise ValueError('Seed is not independently cleared')
    seed_frame=int(contact_a['frame'])
    if scene_a['frames_checked']!=1 or len(self_a['samples'])!=1 or self_a['samples'][0]['frame']!=seed_frame:raise ValueError('Seed audit frame mismatch')
    seed_h=np.load(seed_scene/'human_parameters.npz')
    with torch.no_grad():delta.copy_((t(seed_h['incam_body_pose'][seed_frame,indices.numpy()])-params['body_pose'][0,indices]).clamp(-.08,.08))
    seed_receipt=dict(candidate=str(seed),frame=seed_frame,initial_maximum_component_change_rad=float(delta.detach().abs().max()))
optim=torch.optim.Adam([delta],lr=.001);best=None
reference=initial[ids];image_ref=reference[:,:2]/reference[:,2:]
for step in range(400):
    optim.zero_grad();pose=params['body_pose'].clone();pose[:,indices]+=delta
    vertices=model(**dict(params,body_pose=pose))[0]
    gaps,depth=scene_violation(vertices,offset,R,scale,C,ids,selected,boxes)
    image=vertices[ids,:2]/vertices[ids,2:]
    displacement=(vertices[ids]-reference).square().mean()
    loss=1e8*(gaps.square().mean()+gaps.square().max())+displacement*100+100*(image-image_ref).square().mean()+.01*delta.square().mean()
    failed=bool(depth.detach()>1e-8)
    # Among rejected iterates preserve the smallest actual penetration, not a
    # lower composite loss with worse clearance. Passed iterates retain the
    # original objective for selection.
    rank=(float(failed),float(depth.detach()) if failed else float(loss.detach()))
    if best is None or rank<best[0]:best=(rank,delta.detach().clone())
    if step%50==0:print('FREE_ARM_CLEARANCE',step,float(depth.detach()),float(delta.detach().abs().max()),flush=True)
    loss.backward();optim.step()
    with torch.no_grad():delta.clamp_(-.08,.08)
with torch.no_grad():
    delta.copy_(best[1]);pose=params['body_pose'].clone();pose[:,indices]+=delta;vertices=model(**dict(params,body_pose=pose))[0]
    _,depth=scene_violation(vertices,offset,R,scale,C,ids,selected,boxes)
for prefix in ['incam','global']:h[prefix+'_body_pose'][frame,indices.numpy()]+=delta.detach().numpy()
np.savez(out/'human_parameters.npz',**h)
correction['reference_vertices']=vertices.numpy();np.savez(out/'surface_corrective.npz',**correction)
report=dict(candidate_only=True,frame=frame,modified_joints=[13,16,18,20],seed=seed_receipt,maximum_joint_component_change_rad=float(delta.abs().max()),
    maximum_static_scene_penetration_m=float(depth),right_grasp_arm_and_object_track_unchanged=True,independent_self_scene_contact_temporal_audits_required=True)
(out/'free_arm_clearance_receipt.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if depth>1e-8:raise RuntimeError('Clearance candidate did not pass fit gate')
