"""Record scope and numerical changes without judging visual motion quality."""
import json
from pathlib import Path
import numpy as np
R=Path.home()/'kevin/eval_videos';out=R/'demo_reconstruction_v4'
state=json.loads((out/'environment_controller.json').read_text());assert state.get('complete'),state
rows=[];humans=[]
for clip in range(1,7):
 f=out/f'clip{clip:02d}';old=R/f'demo_reconstruction_v3/clip{clip:02d}'
 q=np.load(f/'g1_motion.npz')['qpos'];prior=np.load(old/'g1_motion.npz')['qpos'];audit=json.loads((f/'collision_audit.json').read_text())
 assert np.isfinite(q).all() and audit.get('explicit_contact_pairs',0)>0 and audit.get('collision_detection_enabled'), 'Collision audit is stale or detection was disabled'
 root=np.linalg.norm(q[:,:3]-prior[:,:3],axis=1);joint=np.abs(q[:,7:]-prior[:,7:])
 rows.append(dict(clip=clip,frames=len(q),sampled_poses=4*len(q)-3,collision_check_passed=audit['passed'],max_penetration_m=audit['max_penetration_after_m'],root_correction_max_cm=float(root.max()*100),root_correction_median_cm=float(np.median(root)*100),joint_correction_max_degrees=float(np.degrees(joint.max())),joint_correction_p95_degrees=float(np.degrees(np.percentile(joint,95))),explicit_object_scene_pairs=audit['explicit_contact_pairs']))
 if (f/'human_collision_audit.json').exists():
  h=json.loads((f/'human_collision_audit.json').read_text());current=np.load(f/'human_parameters.npz');previous=np.load(old/'human_parameters.npz')
  def project(archive):
   points=np.einsum('fij,fkj->fki',archive['K_fullimg'],archive['incam_joints_smpl24']);return points[...,:2]/points[...,2:]
  shift=np.linalg.norm(project(current)-project(previous),axis=-1)
  humans.append(dict(clip=clip,passed=h['passed'] and h.get('collision_detection_enabled',False),max_penetration_m=h['max_penetration_after_m'],frames_with_penetration=h['frames_with_penetration'],interpolated_samples_with_penetration=h.get('interpolated_samples_with_penetration'),median_projected_joint_shift_px=float(np.median(shift)),p95_projected_joint_shift_px=float(np.percentile(shift,95)),scope=h['scope']))
report=dict(status='review candidate',clips=rows,all_sampled_robot_object_collision_checks_pass=all(r['collision_check_passed'] for r in rows),texture_method='Surface-local UV coordinates; procedurally completed materials with observed median colors; no camera-projected texture clamping',geometry='Editable room/surface/prop parameters retained; hidden surfaces estimated',human_motion='Preserved v3; human self/scene collision clearance NOT established',scope='Collision checks use configured robot collision geometry and inferred scene; exclude bilateral knee-to-ankle-roll hull overlaps present in neutral model. 0.1 mm tolerance; 120 Hz sampled interpolation, not a continuous-time guarantee. No dynamics or task success validation.',review_required=True)
report['human_motion']=dict(completed_clips=humans,all_six_proxy_audits_pass=len(humans)==6 and all(h['passed'] for h in humans),exact_skin_collision_clearance_established=False)
(out/'revision_summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
