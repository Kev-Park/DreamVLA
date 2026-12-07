"""Transfer a rim grasp between matching procedural crate cross-sections."""
import argparse,json
from pathlib import Path
import mujoco,numpy as np
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('target',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
models=[mujoco.MjModel.from_xml_path(str(folder/'scene.xml')) for folder in [a.source,a.target]]
grasp=json.loads((a.source/'bimanual_grasp_candidate.json').read_text());offsets={}
for side,rail_name,brace_name in [('left','v4_geom_119','v4_geom_124'),('right','v4_geom_109','v4_geom_112')]:
 rails=[];braces=[]
 for m in models:
  rail=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,rail_name);brace=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,brace_name)
  if min(rail,brace)<0:raise ValueError('Target is not the same procedural crate family')
  if m.geom_type[rail]!=mujoco.mjtGeom.mjGEOM_BOX or m.geom_type[brace]!=mujoco.mjtGeom.mjGEOM_BOX:raise ValueError('Crate contact solids changed')
  rails.append(rail);braces.append(brace)
 np.testing.assert_allclose(models[0].geom_size[rails[0],[0,2]],models[1].geom_size[rails[1],[0,2]],atol=1e-12,rtol=0)
 np.testing.assert_allclose(models[0].geom_size[braces[0],:2],models[1].geom_size[braces[1],:2],atol=1e-12,rtol=0)
 for ids in [rails,braces]:np.testing.assert_allclose(models[0].geom_quat[ids[0]],models[1].geom_quat[ids[1]],atol=1e-12,rtol=0)
 delta=models[1].geom_pos[rails[1]]-models[0].geom_pos[rails[0]];delta=delta.copy();delta[1]=models[1].geom_pos[braces[1],1]-models[0].geom_pos[braces[0],1]
 grasp[side]['wrist_position_in_object']=(np.array(grasp[side]['wrist_position_in_object'])+delta).tolist();offsets[side]=delta.tolist()
grasp.update(candidate_only=True,source=str(a.source.resolve()),target=str(a.target.resolve()),transfer_translation_m=offsets,contact_cross_sections_equal=True,wholebody_geometry_and_gravity_audits_required=True)
a.destination.parent.mkdir(parents=True,exist_ok=True)
if a.destination.exists():raise FileExistsError(a.destination)
a.destination.write_text(json.dumps(grasp,indent=2));print(json.dumps(offsets),flush=True)
