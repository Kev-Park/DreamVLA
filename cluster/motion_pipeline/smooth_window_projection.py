"""Low-dimensional smooth joint corrections with the same clearance/rate tests.

Compact correction modes leave the surrounding trajectory exactly unchanged.
The full-scene audit remains independent of this local parameterization.
"""
import numpy as np
from scipy.optimize import minimize,Bounds,LinearConstraint


def project(P,Q,center,radius):
    first=max(getattr(P,'edit_first_frame',0),center-radius+1);last=min(getattr(P,'edit_last_frame',len(Q)-1)+1,center+radius+1);n=last-first;k=P.k
    assert n>0,'No editable pose in this repair window'
    target=Q[first:last,P.indices].copy();seed=target.ravel()
    u=(np.arange(n)+1)/(n+1);bump=16*u*u*(1-u)*(1-u);modes=min(n,3 if radius<=4 else 4 if radius<=8 else 5)
    B=bump[:,None]*np.polynomial.legendre.legvander(2*u-1,modes-1)
    B/=np.max(abs(B),axis=0);A=np.kron(B,np.eye(k));variables=A.shape[1]
    locations=[(i,0.) for i in range(first,last)]
    locations.extend((i,u) for i in range(max(0,first-1),min(len(Q)-1,last)) for u in [.25,.5,.75])
    locations.extend((i,u) for i,u in getattr(P,'critical_locations',set()) if max(0,first-1)<=i<min(len(Q)-1,last))
    locations=sorted(set(locations));pairs=P.nearby_pairs(Q,locations)
    D=np.kron(np.diff(np.eye(n),axis=0),np.eye(k));L=D@A;base_velocity=D@seed;scale=np.tile(P.velocity_limit/30,n-1)
    weights=np.tile(np.where(P.active_variables,np.where(P.fingers,.3,1.),10.),n)
    low=np.maximum(P.low[first:last].ravel(),seed-.12);high=np.minimum(P.high[first:last].ravel(),seed+.12)
    def make(v):
        out=Q.copy();out[first:last,P.indices]=(seed+A@v).reshape(n,k);return out
    def objective(v):
        change=A@v;return .5*np.sum(weights*change**2)+.1*np.sum((base_velocity+L@v)**2)
    def gradient(v):return A.T@(weights*(A@v))+.2*L.T@(base_velocity+L@v)
    gap=dict(type='ineq',fun=lambda v:P.gap_rows(make(v),locations,pairs,first,last),jac=lambda v:P.gap_rows(make(v),locations,pairs,first,last,True)@A)
    constraints=[gap,LinearConstraint(L,-scale-base_velocity,scale-base_velocity),LinearConstraint(A,low-seed,high-seed)];edges=[]
    for boundary,neighbor in [(0,first-1),(n-1,last)]:
        if not 0<=neighbor<len(Q):continue
        E=A[boundary*k:(boundary+1)*k];baseline=target[boundary];width=P.velocity_limit/30
        lower=Q[neighbor,P.indices]-width-baseline;upper=Q[neighbor,P.indices]+width-baseline
        edges.append((E,lower,upper));constraints.append(LinearConstraint(E,lower,upper))
    start=np.zeros(variables)
    fit=minimize(objective,start,jac=gradient,method='SLSQP',bounds=Bounds(-np.full(variables,.3),np.full(variables,.3)),constraints=constraints,options=dict(maxiter=60,ftol=1e-9))
    def violation(v):
        clearance=max(0.,float(-gap['fun'](v).min(initial=1.))/100)
        rate=max(0.,float((abs(base_velocity+L@v)-scale).max(initial=0.)))
        joint=max(0.,float((low-seed-A@v).max(initial=0.)),float((seed+A@v-high).max(initial=0.)))
        for E,lo,hi in edges:rate=max(rate,float((lo-E@v).max(initial=0.)),float((E@v-hi).max(initial=0.)))
        return clearance,rate,joint
    before,after=violation(start),violation(fit.x)
    accepted=after[2]<=max(1e-8,before[2]) and after[0]<=before[0]+1e-8 and (after[0]<before[0]-1e-8 or after[1]<=before[1]+1e-8)
    if accepted:Q[first:last,P.indices]=(seed+A@fit.x).reshape(n,k)
    return dict(first=first,last=last,parameterization='Compact smooth Legendre joint-correction modes',modes=modes,variables=variables,full_pose_variables=n*k,nearby_pairs=len(pairs),converged=bool(fit.success),accepted=bool(accepted),before=before,after=after,iterations=int(fit.nit),message=str(fit.message))
