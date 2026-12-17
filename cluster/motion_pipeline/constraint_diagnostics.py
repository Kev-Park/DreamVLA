"""Read-only residual inspection of an AnyTO NLP, without changing its objective."""
import numpy as np


def inspect(nlp, x, groups):
    if len(x) != nlp.nx:
        raise ValueError('Saved state does not match compiled variable count')
    rows = []
    for i, (fun, indices, lo, hi, cost, params) in enumerate(nlp.blocks):
        if cost:
            continue
        mapped = fun.map(indices.shape[1])
        values = np.asarray(mapped(x[indices], params) if params is not None else mapped(x[indices]))
        if not np.isfinite(values).all():
            raise ValueError(f'Nonfinite constraint block {i}')
        errors = np.maximum(np.maximum(lo-values, values-hi), 0)
        row, column = np.unravel_index(np.argmax(errors), errors.shape)
        group = next(name for start, end, name in groups if start <= i < end)
        rows.append(dict(block=i, group=group, maximum_violation=float(errors[row,column]),
                         row=int(row), column=int(column), value=float(values[row,column]),
                         lower=float(np.broadcast_to(lo, values.shape)[row,column]),
                         upper=float(np.broadcast_to(hi, values.shape)[row,column])))
    lower, upper = np.concatenate(nlp.lbx), np.concatenate(nlp.ubx)
    return dict(constraint_blocks=sorted(rows, key=lambda row: -row['maximum_violation']),
                maximum_variable_bound_violation=float(np.maximum(np.maximum(lower-x,x-upper),0).max()),
                note='Residual units and scaling differ by block; rankings are diagnostic, not physical severity.')
