import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_lyapunov
exec(open('explore.py').read().split("for N in [1e-4")[0])
# log coordinates for U and I: y=(u,i,E,V)
def rhsl(t,y,N):
    u,i,E,V=y; U=np.exp(min(u,5)); I=np.exp(min(i,5)); R=np.exp(min(u-i,600))
    return [1-I-U-V-E, R*V-g*E-dI, c*I-dE*E, N+al*dI*I-dV*V]
def jacl(t,y,N):
    u,i,E,V=y; U=np.exp(min(u,5)); I=np.exp(min(i,5)); R=np.exp(min(u-i,600))
    return np.array([[-U,-I,-1,-1],[R*V,-R*V,-g,R],[0,c*I,-dE,0],[0,al*dI*I,0,-dV]])
rng=np.random.default_rng(3)
for N in [1.0,0.01]:
    P=eq(N)[0]; A=jac(P,N); Dg=np.diag(P); As=np.linalg.inv(Dg)@A@Dg
    Pm=solve_continuous_lyapunov(As.T,-np.eye(4))
    def W(y): x=np.array([np.exp(y[0]),np.exp(y[1]),y[2],y[3]]); d=(x-P)/P; return d@Pm@d
    r=0.04
    res=[]
    for k in range(60):
        x0=np.array([rng.uniform(1e-6,1),10**rng.uniform(-8,0),10**rng.uniform(-3,np.log10(c/dE)),10**rng.uniform(np.log10(N/dV),np.log10((N+al*dI)/dV))])
        y0=[np.log(x0[0]),np.log(x0[1]),x0[2],x0[3]]
        def ev(t,y,NN): return W(y)-r
        ev.terminal=True
        s=solve_ivp(rhsl,(0,1e5),y0,args=(N,),method='Radau',jac=jacl,rtol=1e-8,atol=1e-10,events=ev)
        res.append((s.t[-1] if s.status==1 else np.inf, s.y[0].min(), x0[2]))
    T=np.array([a for a,_,_ in res])
    print(f"N={N}: entered {np.isfinite(T).sum()}/60; median {np.median(T):.1f} max {T.max():.1f}")
    for t,umin,E0 in sorted(res,key=lambda z:-z[0])[:5]: print(f"   t={t:.1f}  min ln U={umin:.1f}  E0={E0:.1f}")
