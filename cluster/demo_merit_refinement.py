"""Numerical trust-region fallback for nonsmooth contact linearizations."""
import numpy as np
from scipy.optimize import minimize

def refine_merit(evaluate,lower,upper,initial_score):
    scale=np.maximum(np.maximum(np.abs(lower),np.abs(upper)),1e-9)
    normalization=max(1.,initial_score)
    result=minimize(lambda u:evaluate(u*scale)/normalization,np.zeros(len(lower)),
                    method='SLSQP',bounds=list(zip(lower/scale,upper/scale)),
                    options=dict(maxiter=60,ftol=1e-11,eps=1e-5))
    step=result.x*scale
    score=float(evaluate(step))
    return step,score,dict(success=bool(result.success),iterations=int(result.nit),message=str(result.message))
