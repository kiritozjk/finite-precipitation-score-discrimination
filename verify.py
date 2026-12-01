"""Numerical corroboration of the finite-forecast discrimination bound.
The theorem is analytic; this script is not its proof.
"""
import numpy as np
from scipy.optimize import minimize_scalar, minimize
from itertools import product

def sd(p,d):
    return np.sqrt(p@((d-p@d)**2))

def optimum(p,q):
    h=p-q
    def M(l):
        return l*(1-l)*np.sum(h*h/((1-l)*p+l*q))
    opt=minimize_scalar(lambda l:-M(l),bounds=(0,1),method='bounded',options={'xatol':1e-13})
    assert opt.success
    l=opt.x; m=(1-l)*p+l*q
    d=h/m; d=d/(h@d)
    sp,sq=sd(p,d),sd(q,d)
    d+=sp/(sp+sq)-p@d
    return np.sqrt(M(l)/(1-M(l))),d

def extend_table(P,S):
    """Explicit nonsmooth strictly proper extension with identical table rows."""
    gap=P@S.T-np.diag(P@S.T)[:,None]
    dist=((P[:,None,:]-P[None,:,:])**2).sum(axis=2)
    off=~np.eye(len(P),dtype=bool)
    assert (gap[off]>0).all()
    eps=.5*np.min(gap[off]/dist[off])
    B=S+eps*(2*P-(P*P).sum(axis=1)[:,None])
    def score(r):
        j=np.argmax(-B@r)
        return eps*((r*r).sum()-2*r)+B[j]
    return score,eps

if __name__=='__main__':
    rng=np.random.default_rng(20261201)
    n=0; worst=0; maxerr=0
    for k in range(2,13):
        for _ in range(25):
            p,q=rng.dirichlet(np.ones(k)),rng.dirichlet(np.ones(k))
            b,d=optimum(p,q)
            z=min(p@d/sd(p,d),-q@d/sd(q,d))
            maxerr=max(maxerr,abs(z-b))
            h=p-q
            res=minimize(lambda x: sd(p,x)+sd(q,x),d-d.mean(), constraints=[{'type':'eq','fun':lambda x:h@x-1},{'type':'eq','fun':lambda x: x.mean()}],method='SLSQP',options={'ftol':1e-11,'maxiter':500})
            assert res.success, res.message
            worst=max(worst,abs(1/res.fun-b))
            assert abs(1/res.fun-b)<1e-6
            f,e=extend_table(np.array([p,q]),np.array([np.zeros(k),d]))
            assert np.max(np.abs(f(p)))<1e-10 and np.max(np.abs(f(q)-d))<1e-10
            for _ in range(5):
                r,t=rng.dirichlet(np.ones(k)),rng.dirichlet(np.ones(k))
                assert r@(f(t)-f(r))>=e*np.sum((r-t)**2)-1e-10
            n+=1
    print('random pairs:',n,'max attainment discrepancy:',maxerr,'max independent numerical optimization discrepancy:',worst)
    states=list(product([0,1],repeat=4))
    p=np.full(16,.2/16);q=p.copy()
    for x in [(1,1,0,0),(0,0,1,1)]:p[states.index(x)]+=.4
    for x in [(1,0,1,0),(0,1,0,1)]:q[states.index(x)]+=.4
    event=np.array([any(x[i]==x[i+1]==0 for i in range(3)) for x in states])
    assert np.allclose(p@np.array(states),q@np.array(states))
    assert np.allclose(np.bincount(np.sum(states,axis=1),weights=p),np.bincount(np.sum(states,axis=1),weights=q))
    print('dry-spell probability',p@event,q@event)
    print('full optimum',optimum(p,q)[0])
    print('event optimum',abs(p@event-q@event)/(sd(p,event)+sd(q,event)))
    print('PASS')
