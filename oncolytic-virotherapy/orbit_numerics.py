import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
exec(open('explore.py').read().split("for N in [1e-4")[0])
N=1/2000
P=eq(N)[0]
def F(t,x): return rhs(t,x,N)
def Jf(t,x): return jac(x,N)
# settle on the attractor
s=solve_ivp(F,(0,5000),P*1.05,method='LSODA',rtol=1e-12,atol=1e-16,jac=Jf)
x=s.y[:,-1]
# section: U = P*U, crossing with U increasing
Us=P[0]
def ev(t,x): return x[0]-Us
ev.direction=1
s=solve_ivp(F,(0,400),x,method='LSODA',rtol=1e-12,atol=1e-16,events=ev,jac=Jf,dense_output=True)
cr=s.t_events[0]; print("crossing times:",cr[:6]); T=np.diff(cr); print("periods:",T[:5])
x0=s.y_events[0][-1]; Tp=T[-1]
# variational: monodromy
def FV(t,z):
    x=z[:4]; M=z[4:].reshape(4,4)
    return np.concatenate([F(t,x), (jac(x,N)@M).ravel()])
sv=solve_ivp(FV,(0,Tp),np.concatenate([x0,np.eye(4).ravel()]),method='LSODA',rtol=1e-12,atol=1e-16,dense_output=True)
M=sv.y[4:,-1].reshape(4,4); mu=np.linalg.eigvals(M)
print("x0 on section:",x0); print("period",Tp); print("Floquet multipliers:",sorted(mu,key=abs))
ts=np.linspace(0,Tp,20000); X=sv.sol(ts)[:4]
for nm,row in zip("UIEV",X): print(nm,"range",row.min(),row.max())
# stiffness: eigenvalues of J along orbit
lam=[np.linalg.eigvals(jac(X[:,k],N)) for k in range(0,20000,500)]
print("max |eig J| along orbit:",max(abs(l).max() for l in lam), " min real:",min(l.real.min() for l in lam))
np.save('orbit_x0.npy',np.concatenate([x0,[Tp]]))
