"""Preserve accepted reaches and refine only the later bottle carry."""
from pathlib import Path
import shutil,json,argparse
import numpy as np
from fit_demo_dreamcontrol_hands import write

def run(c):
 b=Path.home()/'kevin/eval_videos';src=b/f'demo_reconstruction_v12_{"wholebody4" if c==3 else "bottles4"}/clip{c:02d}';dst=b/f'demo_reconstruction_v12_carry_seeds/clip{c:02d}';dst.mkdir(parents=True,exist_ok=False)
 for p in src.iterdir():
  if p.is_file() and p.suffix in ['.json','.xml','.npz']:shutil.copy2(p,dst/p.name)
 (dst/'environment').symlink_to((src/'environment').resolve(),target_is_directory=True);shutil.copy2(src.parent/'shared_scene.json',dst.parent/'shared_scene.json')
 o=np.load(dst/'object_motion.npz');start=int(np.flatnonzero(o['position'][:,2]>.25)[0]);s=json.loads((dst/'manual_path_edits.json').read_text());s.update(repair_start_frame=start,carry_refinement='Relax unused arm beside hip; remove lateral torso lean while retaining forward reach');write(dst/'manual_path_edits.json',s);print('CARRY_START',c,start,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--clip',type=int,required=True);a=p.parse_args();run(a.clip)
