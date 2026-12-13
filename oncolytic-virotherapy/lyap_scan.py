"""Quick feasibility scan: is there a Lyapunov function of the form
   W = sum_k w_k (x_k - x*_k - x*_k ln(x_k/x*_k))  (+ optional quadratic cross terms)
with dW/dt <= 0 on sampled points of the absorbing region?  LP in the coefficients."""
import numpy as np
from scipy.optimize import linprog
exec(open('explore.py').read().split("for N in [1e-4")[0])
rng=np.random.default_rng(0)
def samples(N,P,n=20000):
    # sample on the attracting region: log-uniform around equilibrium, plus trajectory points
    X=P*np.exp(rng.uniform(-3,3,(n,4)))
    X[:,0]=np.minimum(X[:,0],1)
    return X
def basis(X,N,P,quad):
    F=np.array([rhs(0,x,N) for x in X])
    D=X-P
    cols=[D[:,k]/X[:,k]*F[:,k] for k in range(4)]          # Volterra terms
    names=[f"V{k}" for k in range(4)]
    if quad:
        for k in range(4):
            for l in range(k,4):
                cols.append(D[:,k]*F[:,l]+D[:,l]*F[:,k]); names.append(f"q{k}{l}")
    return np.array(cols).T, names
for N in [5,1,0.1,0.01,0.002]:
    P=eq(N)[0]; X=samples(N,P)
    for quad in [False]:
        Bm,names=basis(X,N,P,quad)
        scale=np.sum(((X-P)/P)**2,axis=1)
        nb=Bm.shape[1]
        # variables: coefficients a (Volterra weights >= 1e-3 normalized sum=1); minimize t s.t. B a <= t*scale
        cobj=np.zeros(nb+1); cobj[-1]=1
        A_ub=np.hstack([Bm, -scale[:,None]]); b_ub=np.zeros(len(X))
        A_eq=np.zeros((1,nb+1)); A_eq[0,:4]=1; b_eq=[1]
        bounds=[(1e-6,None)]*4+[(None,None)]*(nb-4)+[(None,None)]
        res=linprog(cobj,A_ub=A_ub,b_ub=b_ub,A_eq=A_eq,b_eq=b_eq,bounds=bounds,method='highs')
        print(f"N={N}: Volterra-only best t = {res.x[-1]:.3e} (need <0)  weights={np.round(res.x[:4],6)}")
