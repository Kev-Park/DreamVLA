"""Reaudit a saved candidate with the current diagnostics; never rerun optimization."""
import argparse
import json
from pathlib import Path
import numpy as np
from .runtime import upstream, make_problem, audit
from .spec import load, digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    parser.add_argument('candidate',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=False,parents=True)
    upstream()
    problem=make_problem(load(args.spec),args.output)
    candidate=np.load(args.candidate)['qpos']
    assert candidate.shape==problem['values']['qpos'].shape
    Q=problem['Q'].copy()
    for old,new,width in problem['mapping']:
        Q[:,new:new+width]=candidate[:,old:old+width]
    report=dict(candidate_sha256=digest(args.candidate),input_sha256=problem['hashes'],
                baseline=audit(problem,problem['Q']),candidate=audit(problem,Q),
                optimization_rerun=False)
    (args.output/'diagnostics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report['candidate']))


if __name__=='__main__':main()
