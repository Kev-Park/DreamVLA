"""Read-only support-function audit; no optimizer or trajectory mutation."""
import json
from pathlib import Path
import argparse
import numpy as np
import mujoco
from .runtime import upstream
from .native_separation import add_clearance

def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    upstream()
    from anyto.robot import Robot
    class Layout:
        nx=0
        def var(self,n,m,**kwargs):
            result=np.arange(self.nx,self.nx+n*m).reshape(n,m);self.nx+=n*m;return result
        def bound(self,*args):pass
        def subject_to(self,*args):pass
    root=a.root.expanduser();contacts=root/'contact_hypothesis_v4'
    h=json.loads((contacts/'contact_hypothesis.json').read_text())
    robot=Robot(root/'embodiment/robot_spec.json',symmetrize=False,use_limit_overrides=False)
    obj=Robot(contacts/'object_spec.json',symmetrize=False,use_limit_overrides=False)
    state=np.load(root/'contact_seed_03/optimizer_state.npz')
    model=mujoco.MjModel.from_xml_path(str(contacts/'optimization_scene.xml'))
    report=add_clearance(Layout(),robot,obj,model,mujoco.MjData(model),h['registration'],None,None,
        state['robot'][:,0],state['object'][:,0],{s['geom']:s['normal'] for s in h['surfaces'].values()})[-1]
    a.output.expanduser().write_text(json.dumps(report,indent=2))
    print(json.dumps(sorted(report['initial_pair_diagnostics'],key=lambda x:abs(x['symbolic_gap_m']-x['native_gap_m']),reverse=True)[:8]),flush=True)
if __name__=='__main__':main()
