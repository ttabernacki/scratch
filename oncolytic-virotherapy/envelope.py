import numpy as np
from scipy.integrate import solve_ivp
exec(open('probe_log.py').read().split("rng=np.random")[0])
rng=np.random.default_rng(5)
for N in [1.0,0.01]:
    P=eq(N)[0]; print("N",N,"P*",P)
    for tcut in [5,10,20,40]:
        lo=np.full(4,np.inf); hi=-lo
        for k in range(40):
            x0=np.array([rng.uniform(1e-3,1),10**rng.uniform(-8,0),10**rng.uniform(-3,np.log10(c/dE)),10**rng.uniform(np.log10(N/dV),np.log10((N+al*dI)/dV))])
            y0=[np.log(x0[0]),np.log(x0[1]),x0[2],x0[3]]
            s=solve_ivp(rhsl,(0,tcut+30),y0,args=(N,),method='Radau',jac=jacl,rtol=1e-8,atol=1e-10,dense_output=True)
            Y=s.sol(np.linspace(tcut,tcut+30,3000)); X=np.vstack([np.exp(Y[0]),np.exp(Y[1]),Y[2],Y[3]])
            lo=np.minimum(lo,X.min(1)); hi=np.maximum(hi,X.max(1))
        print(f"  t>{tcut}: U[{lo[0]:.2e},{hi[0]:.3f}] I[{lo[1]:.2e},{hi[1]:.2e}] E[{lo[2]:.2e},{hi[2]:.2f}] V[{lo[3]:.3f},{hi[3]:.3f}]")
