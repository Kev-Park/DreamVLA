"""Measure background storage contact gaps in compiled v8 scenes."""
import itertools,json
from pathlib import Path
import mujoco,numpy as np

ROOT=Path.home()/'kevin/eval_videos/demo_reconstruction_v8'
def main():
 for folder in sorted(ROOT.glob('clip*')):
  if not folder.is_dir():continue
  m=mujoco.MjModel.from_xml_path(str(folder/'scene.xml'));d=mujoco.MjData(m);mujoco.mj_forward(m,d)
  def bounds(name):
   i=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'v6_'+name);assert i>=0,name
   assert m.geom_type[i]==mujoco.mjtGeom.mjGEOM_BOX
   vertices=np.array(list(itertools.product([-1,1],repeat=3)))*m.geom_size[i]
   vertices=vertices@d.geom_xmat[i].reshape(3,3).T+d.geom_xpos[i]
   return vertices.min(0),vertices.max(0)
  records=[]
  for obj in ['detail_rear_cabinet','detail_rear_storage_crate']:
   low,high=bounds(obj);sl,sh=bounds(obj+'_support');gap=low[2]-sh[2]
   assert abs(gap)<1e-6,(obj,gap)
   assert (low[:2]>=sl[:2]-1e-6).all() and (high[:2]<=sh[:2]+1e-6).all(),obj
   records.append(dict(object=obj,gap_m=float(gap),footprint_inside_support=True))
   legs=[obj+'_cabinet_body'] if obj.endswith('cabinet') else [obj+f'_leg_{i}_{j}' for i,j in itertools.product(range(2),repeat=2)]
   floor_top=bounds('floor_slab')[1][2]
   for leg in legs:
    ll,lh=bounds(leg);ground_gap=ll[2]-floor_top;support_gap=sl[2]-lh[2]
    assert max(abs(ground_gap),abs(support_gap))<1e-6,(leg,ground_gap,support_gap)
    records.append(dict(object=leg,floor_gap_m=float(ground_gap),platform_gap_m=float(support_gap)))
  (folder/'compiled_support_checks.json').write_text(json.dumps(dict(passed=True,measurements=records,scope='Box/crate support contacts, containment, and support-to-floor continuity measured in compiled geometry; excludes dynamics and general collision clearance'),indent=2))
  print('COMPILED_SUPPORT_OK',folder.name,flush=True)
if __name__=='__main__':main()
