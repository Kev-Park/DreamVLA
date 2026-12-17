"""Reuse rejected numerical iterates while retaining collision cuts and provenance.

An iterate is never promoted to a reference or accepted motion by this helper.
"""
import json
from pathlib import Path
import numpy as np
from .spec import digest


def load_iteration(folder, input_hashes, frames, duration, contacts, spec):
    folder=Path(folder).expanduser()
    report=json.loads((folder/'report.json').read_text())
    previous_spec=json.loads((folder/'resolved_spec.json').read_text())
    for name in ('embodiment','contacts','seed','source','reference','alignment','source_frames','intervals','contact_mode'):
        if previous_spec[name]!=spec[name]:
            raise ValueError('Refinement changed specification: '+name)
    if report['status']!='solver_returned' or report['source_frames']!=frames:
        raise ValueError('Refinement requires a terminal iterate on identical source frames')
    shared=set(report['input_sha256']) & set(input_hashes)
    if any(report['input_sha256'][p]!=input_hashes[p] for p in shared):
        raise ValueError('Refinement input identity changed')
    data=dict(np.load(folder/'collocation.npz'))
    bodies={name:{key:data[key+name] for key in ('Q','V','A','Am')} for name in ('robot','object')}
    forces={c.name:{key:data[key+c.name] for key in ('F','Fm')} for c in contacts}
    cuts=json.loads((folder/'clearance_audit.json').read_text())
    collisions=json.loads((folder/'collision_report.json').read_text())
    files=('report.json','resolved_spec.json','collocation.npz','clearance_audit.json','collision_report.json')
    provenance=dict(purpose='Numerical warm start and constraint generation only; rejected motion is not a reference',
                    input_sha256={str(folder/name):digest(folder/name) for name in files})
    return [dict(T=duration,bodies=bodies,contacts=forces)],cuts,collisions,provenance


def constraints_for_sample(cuts, collisions, key, index, time_s, half_interval):
    row=next(r for r in cuts if r['key']==key and r['index']==index)
    pairs={tuple(p) for p in row['pairs']}
    failures={}
    for sample in collisions:
        if abs(sample['source_time_s']-time_s)>half_interval+1e-8:
            continue
        for c in sample['contacts']:
            pair=tuple(c['pair']);pairs.add(pair)
            failures[pair]=min(failures.get(pair,0),c['gap_m'])
    # Materialize the four deepest actual failures, and keep previously added
    # full constraints. Remaining omitted vertices receive the audited cuts.
    full={tuple(p) for p in row.get('fully_materialized_pairs',[])}
    full.update(sorted(failures,key=failures.get)[:4])
    return dict(required_pairs=sorted(pairs),cut_history=row['next_vertex_cuts'],full_pairs=sorted(full))
