"""Separate posed-template crossings from cached displacement crossings.

Read-only diagnostic on an immutable snapshot. No candidate is promoted.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from repair_demo_rest_surface import intersections

p = argparse.ArgumentParser()
p.add_argument('correction', type=Path)
p.add_argument('destination', type=Path)
a = p.parse_args()
d = np.load(a.correction)
v, offset, faces = d['reference_vertices'], d['offset'], d['faces']
rows = []
for scale in (0., .25, .5, .75, 1.):
    pairs = intersections(v + scale * offset, faces)
    involved = np.unique(faces[pairs]) if len(pairs) else np.array([], dtype=int)
    rows.append(dict(offset_scale=scale, crossing_count=len(pairs),
                     face_pairs=pairs.tolist(),
                     involved_offset_max_m=float(np.linalg.norm(offset[involved], axis=1).max()) if len(involved) else 0.))
report = dict(source=str(a.correction.resolve()), frame=int(d['source_frame']),
              diagnostic_only=True, rows=rows)
with a.destination.open('x') as f:
    json.dump(report, f, indent=2)
print(json.dumps(report), flush=True)
