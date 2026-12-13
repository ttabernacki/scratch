import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_lyapunov
exec(open('explore.py').read().split("for N in [1e-4")[0])
rng=np.random.default_rng(3)
for N in [1.0, 0.1, 0.01, 0.002]:
    P=eq(N)[0]; A=jac(P,N)
    # scaled coordinates d = (x-P)/P  -> A_s = D^-1 A D
    Dg=np.diag(P); As=np.linalg.inv(Dg)@A@Dg
    Pm=solve_continuous_lyapunov(As.T,-np.eye(4))
    def W(x): d=(x-P)/P; return d@Pm@d
    def dW(x): d=(x-P)/P; f=np.array(rhs(0,x,N))/P; return 2*d@Pm@f
    # estimate largest level r with dW<0 on {W<=r}: sample directions
    rs=[]
    for k in range(4000):
        u=rng.normal(size=4); u/=np.sqrt(u@Pm@u)   # W(P+P*s*u)=s^2
        s=np.logspace(-4,1,300)
        bad=[si for si in s if np.all(P*(1+si*u)>0) and dW(P*(1+si*u))>=0]
        bad2=[si for si in s if not np.all(P*(1+si*u)>0)]
        b=min(bad+bad2) if (bad or bad2) else 10
        rs.append(b**2)
    rloc=min(rs)
    # time for random absorbing-region initial data to enter {W <= rloc/2}
    times=[]
    for k in range(60):
        x0=np.array([rng.uniform(1e-6,1),10**rng.uniform(-8,0),10**rng.uniform(-3,np.log10(c/dE)),10**rng.uniform(np.log10(N/dV),np.log10((N+al*dI)/dV))])
        def ev(t,x,NN): return W(x)-rloc/2
        ev.terminal=True
        s=solve_ivp(rhs,(0,5000),x0,args=(N,),method='LSODA',rtol=1e-9,atol=1e-14,events=ev)
        times.append(s.t[-1] if s.status==1 else np.inf)
    eigs=np.linalg.eigvals(A)
    print(f"N={N}: eig(J) real parts {np.round(sorted(eigs.real),4)}; local Lyapunov level r ~ {rloc:.3e} (relative radius ~{np.sqrt(rloc/np.linalg.eigvalsh(Pm).max()):.2e}); entry times: median {np.median(times):.1f}, max {np.max(times):.1f}")
