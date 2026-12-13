import numpy as np
exec(open('lyap_scan2.py').read().split("for N in [5,2")[0])
pairs=[(k,l) for k in range(4) for l in range(k,4)]
def dW(N,a,bq,X):
    P=eq(N)[0]; F=np.array([rhs(0,x,N) for x in X]); D=X-P; S=D/P; FS=F/P
    v=sum(a[k]*D[:,k]/X[:,k]*F[:,k] for k in range(4))
    for (k,l),b in zip(pairs,bq):
        v=v+b*(S[:,k]*FS[:,l]+S[:,l]*FS[:,k] if k!=l else 2*S[:,k]*FS[:,k])
    return v, np.sqrt(np.sum(S**2,axis=1))
r2=np.random.default_rng(7)
for N in [5,1,0.1,0.03]:
    t,a,bq=run(N)
    P=eq(N)[0]
    for spread in [2.5,5,10]:
        X=P*np.exp(r2.uniform(-spread,spread,(100000,4))); X[:,0]=np.minimum(X[:,0],1.0)
        v,dist=dW(N,a,bq,X)
        bad=v>0
        print(f"N={N} spread e^±{spread}: frac dW>0 = {bad.mean():.4f}", (f"; worst at x/P*={np.round(X[np.argmax(v)]/P,3)}" if bad.any() else ""))
