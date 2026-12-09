"""Export a bounded diagnostic pose to a fresh folder and independently audit it."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
import numpy as np
import torch
from demo_human_surface import load_surface

p=argparse.ArgumentParser()
for key in ['source','correction','probe','destination']:p.add_argument(key,type=Path)
a=p.parse_args();src=a.source.resolve();out=a.destination.resolve()
report=json.loads(a.probe.read_text());frame=report['frame']
candidates=[x for direction in report['sequential_refinements'] for x in direction['iterations'] if x['table_crossings']==0]
if not candidates:raise ValueError('No table-clear diagnostic candidate')
# Match the probe's minimum-L1 objective when several directions clear the table.
candidate=min(candidates,key=lambda row:sum(abs(x) for x in row['delta']))
delta=np.array(candidate['delta']);indices=np.array([3*(j-1)+k for j in [13,16,18,20] for k in range(3)])
if delta.shape!=(12,) or not np.isfinite(delta).all() or abs(delta).max()>.08000001:raise ValueError('Invalid bounded correction')
h=dict(np.load(src/'human_parameters.npz'));correction=dict(np.load(a.correction))
if int(correction['source_frame'])!=frame:raise ValueError('Frame mismatch')
torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model=load_surface(SmplxLite().eval(),src)
model.other_default_pose=torch.tensor(h['incam_other_pose'][frame:frame+1])
def vertices():
    with torch.no_grad():return model(**{k:torch.tensor(h['incam_'+k][frame:frame+1]) for k in ['body_pose','betas','global_orient','transl']})[0].numpy()
if not np.allclose(vertices(),correction['reference_vertices'],atol=1e-6,rtol=0):raise ValueError('Source pose mismatch')
for prefix in ['incam','global']:h[prefix+'_body_pose'][frame,indices]+=delta
correction['reference_vertices']=vertices()
out.mkdir(parents=True,exist_ok=False)
for item in src.iterdir():
    if item.name in {'human_parameters.npz','surface_corrective.npz'} or item.name.endswith('_audit.json'):continue
    (out/item.name).symlink_to(item.resolve(),target_is_directory=item.is_dir())
np.savez(out/'human_parameters.npz',**h);np.savez(out/'surface_corrective.npz',**correction)
receipt=dict(candidate_only=True,frame=frame,delta=delta.tolist(),modified_joints=[13,16,18,20],selection='Minimum L1 joint delta among table-clear diagnostic candidates',candidate_count=len(candidates),
    input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in [src/'human_parameters.npz',a.correction,a.probe]},
    object_track_unchanged=True,temporal_audit_complete=False)
(out/'escape_candidate_receipt.json').write_text(json.dumps(receipt,indent=2))
scripts=Path(__file__).resolve().parent
for script,args in [('audit_demo_human_self.py',['--surface-correction',str(out/'surface_corrective.npz')]),
                    ('audit_demo_human_scene_mesh.py',['--surface-correction',str(out/'surface_corrective.npz')]),
                    ('audit_demo_human_grasp.py',[str(out/'surface_corrective.npz')])]:
    subprocess.run([sys.executable,str(scripts/script),str(out),*args],check=True)
sa=json.loads((out/'human_self_intersection_audit.json').read_text());sc=json.loads((out/'human_scene_mesh_audit.json').read_text());co=json.loads((out/'human_grasp_contact_audit.json').read_text())
passed=not(sa['frames_with_intersections'] or sc['worst'] or sc['triangle_box_interior_overlaps'] or sc['triangle_cylinder_interior_overlaps'] or not co['contact_geometry_pass'])
receipt.update(discrete_frame_audits_passed=passed)
(out/'escape_candidate_receipt.json').write_text(json.dumps(receipt,indent=2));print('ESCAPE_CANDIDATE_AUDITED',json.dumps(receipt),flush=True)
if not passed:raise RuntimeError('Independent checks failed; candidate not promoted')
