"""Regression checks: detection must remain active for kinematic-only scenes."""
import mujoco
from refine_demo_scene_v4 import contacts

def main():
 for mocap in [False,True]:
  joint='' if mocap else '<freejoint/>'
  attr='mocap="true"' if mocap else ''
  pair='<contact><pair geom1="ball_geom" geom2="floor"/></contact>' if mocap else ''
  xml=f'<mujoco><option><flag constraint="disable"/></option><worldbody><geom name="floor" type="plane" size="1 1 .1"/><body name="ball" {attr} pos="0 0 .05">{joint}<geom name="ball_geom" type="sphere" size=".1"/></body></worldbody>{pair}</mujoco>'
  model=mujoco.MjModel.from_xml_string(xml);data=mujoco.MjData(model)
  found=contacts(model,data)
  assert found and abs(min(c.dist for c in found)+.05)<1e-7,(mocap,found)
  if mocap:data.mocap_pos[0,2]=.2
  else:data.qpos[2]=.2
  assert not contacts(model,data)
  print('PASS', 'mocap/world' if mocap else 'articulated/world', '50 mm penetration detected; separated pose clear',flush=True)
if __name__=='__main__':main()
