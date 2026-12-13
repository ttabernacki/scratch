import numpy as np, itertools
exec(open('explore.py').read().split("for N in [1e-4")[0])
def comp2(J):
    n=J.shape[0]; pairs=list(itertools.combinations(range(n),2)); m=len(pairs)
    B=np.zeros((m,m))
    for a,(i,j) in enumerate(pairs):
        for b,(k,l) in enumerate(pairs):
            if (i,j)==(k,l): B[a,b]=J[i,i]+J[j,j]
            elif i==k: B[a,b]=J[j,l]
            elif j==l: B[a,b]=J[i,k]
            elif i==l: B[a,b]=-J[j,k]
            elif j==k: B[a,b]=-J[i,l]
    return B
rng=np.random.default_rng(1)
for N in [1.0,0.1,0.01,0.002]:
    worst=-1e9; wx=None
    for k in range(200000):
        U=rng.uniform(0,1); I=10**rng.uniform(-10,0)*(1-U); E=10**rng.uniform(-6,np.log10(c/dE)); V=rng.uniform(N/dV,(N+al*dI)/dV)
        x=np.array([U,I,E,V]); ev=np.sort(np.linalg.eigvals(jac(x,N)).real)
        s=ev[-1]+ev[-2]
        if s>worst: worst=s; wx=x
    P=eq(N)[0]; ev=np.sort(np.linalg.eigvals(jac(P,N)).real)
    print(f"N={N}: max (l1+l2) over samples {worst:.3f} at {wx};  at P*: {ev[-1]+ev[-2]:.3f}")
