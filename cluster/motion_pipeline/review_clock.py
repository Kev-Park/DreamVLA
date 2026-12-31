"""Keep the complete measured replay while holding exhausted source references."""
import numpy as np


def clocks(times,rate,reference_end,freeze=None):
    assert 0.<rate<=1. and len(times)>1
    end=float(times[-1]) if freeze is not None else float(times[-1])*rate
    display=np.arange(int(np.floor(end*30+1e-5))+1)/30
    reference=np.full(len(display),float(freeze)) if freeze is not None else np.minimum(display,reference_end)
    return display,reference,display/rate
