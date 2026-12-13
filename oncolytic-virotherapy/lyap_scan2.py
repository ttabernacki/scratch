import numpy as np
from scipy.optimize import linprog
exec(open('explore.py').read().split("for N in [1e-4")[0])
rng=np.random.default_rng(1)
def run(N,n=30000,spread=2.5):
    P=eq(N)[0]
    X=P*np.exp(rng.uniform(-spread,spread,(n,4))); X[:,0]=np.minimum(X[:,0],1.0)
    F=np.array([rhs(0,x,N) for x in X]); D=X-P
    cols=[D[:,k]/X[:,k]*F[:,k] for k in range(4)]            # Volterra, weights a_k>=0
    pairs=[(k,l) for k in range(4) for l in range(k,4)]
    # quadratic form sum_{k<=l} b_kl d_k d_l  (scaled variables d/P), derivative
    S=D/P; FS=F/P
    for k,l in pairs:
        cols.append(S[:,k]*FS[:,l]+S[:,l]*FS[:,k] if k!=l else 2*S[:,k]*FS[:,k])
    Bm=np.array(cols).T; nb=Bm.shape[1]
    scale=np.sum(S**2,axis=1)/(1+np.sum(S**2,axis=1))
    # vars: a(4), b(10), t, and |offdiag| bounds m(6)
    nv=nb+1+6
    cobj=np.zeros(nv); cobj[nb]=1
    A=[np.concatenate([Bm[i], [-scale[i]], np.zeros(6)]) for i in range(len(X))]
    b=[0.0]*len(X)
    off=[i for i,(k,l) in enumerate(pairs) if k!=l]; diag={k:i for i,(k,l) in enumerate(pairs) if k==l}
    # |b_off| <= m ; diagonal dominance: b_kk >= sum_{l!=k} m_kl/2 + 1e-6
    for j,oi in enumerate(off):
        for sgn in (1,-1):
            row=np.zeros(nv); row[4+oi]=sgn; row[nb+1+j]=-1; A.append(row); b.append(0)
    for k in range(4):
        row=np.zeros(nv); row[4+diag[k]]=-1
        for j,oi in enumerate(off):
            kk,ll=pairs[oi]
            if k in (kk,ll): row[nb+1+j]=0.5
        A.append(row); b.append(0)
    Aeq=np.zeros((1,nv)); Aeq[0,:4]=1; Aeq[0,[4+diag[k] for k in range(4)]]=1
    bounds=[(0,None)]*4+[(None,None)]*10+[(None,None)]+[(0,None)]*6
    res=linprog(cobj,A_ub=np.array(A),b_ub=np.array(b),A_eq=Aeq,b_eq=[1],bounds=bounds,method='highs')
    return res.x[nb], res.x[:4], res.x[4:14]
for N in [5,2,1,0.3,0.1,0.03,0.01,0.003]:
    t,a,bq=run(N)
    print(f"N={N}: margin t={t:.3e} (<0 good)  volterra={np.round(a,4)}  quad_diag={np.round(bq[[0,4,7,9]],4)}")
