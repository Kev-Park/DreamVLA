"""Review both the calibrated references and constrained Kimodo outputs in native geometry."""
from pathlib import Path
import sys
import subprocess
from review_world_motion import run, base

if __name__=='__main__':
    method,study,generation=sys.argv[1:]
    assert method in ('correction','diffusion')
    out=study+'/'+method
    for clip in ('clip03','clip05','clip01','clip04','clip06','clip02'):
        sys.argv[1:]=[out,clip,method,study+'/'+generation]
        run(clip,base/out/clip)
    subprocess.run([sys.executable,str(Path(__file__).with_name('audit_world_interaction.py')),out],check=True)
    print('REVIEW_COMPLETE',method)
