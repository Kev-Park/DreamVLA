"""Matched JOSH depth ablation. Keep all other stages identical."""
from pathlib import Path
import subprocess
import sys
from review_world_motion import base,run

if __name__=='__main__':
    study=sys.argv[1]
    clips=list(sys.argv[2:])
    out=study+'/no_object_depth'
    for i in clips:
        clip=f'clip{int(i):02}'
        sys.argv[1:]=[out,clip,'object_depth_control','object_depth_20261222']
        run(clip,base/out/clip)
        subprocess.run([str(Path.home()/'kevin/envs/sam3d_objects/bin/python'),'-u',
                        str(Path(__file__).with_name('render_josh_placement.py')),
                        study,'--depth-comparison',i],check=True)
    print('CONTROLS_COMPLETE',clips)
