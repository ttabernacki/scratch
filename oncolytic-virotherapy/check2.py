import numpy as np
from scipy.integrate import solve_ivp
exec(open('explore.py').read().split("for N in [1e-4")[0])
N0=0.0008191946111432814
P=eq(N0)[0]; A=jac(P,N0)
f=lambda x,N: np.array(rhs(0,x,N))
def B(x,y):
    xU,xI,xE,xV=x; yU,yI,yE,yV=y
    return np.array([-(xU*yI+xI*yU)-2*xU*yU-(xU*yV+xV*yU)-(xU*yE+xE*yU),(xU*yV+xV*yU)-g*(xI*yE+xE*yI),0,0])
x=np.random.randn(4)*1e-3
print("B check:", np.abs(f(P+x,N0)-f(P,N0)-A@x-0.5*B(x,x)).max())
ev,R=np.linalg.eig(A); k=np.argmin(abs(ev.real)); w=ev[k].imag; q=R[:,k]
if w<0: q=q.conj(); w=-w
q=q/np.linalg.norm(q)
evl,L=np.linalg.eig(A.T); kk=np.argmin(abs(evl+1j*w)); p=L[:,kk]; p=p/np.vdot(p,q).conj()
h11=np.linalg.solve(A,B(q,q.conj())); h20=np.linalg.solve(2j*w*np.eye(4)-A,B(q,q))
l1=(-2*np.vdot(p,B(q,h11))+np.vdot(p,B(q.conj(),h20))).real/(2*w)
print("omega",w,"normalized l1 (|q|=1):",l1)
for dN in [-2e-6,-8e-6,-3.2e-5, 2e-6]:
    N=N0+dN; Pn=eq(N)[0]; x0=Pn*(1+1e-3*np.array([1,-1,1,-1]))
    s=solve_ivp(rhs,(0,40000),x0,args=(N,),method='LSODA',rtol=1e-11,atol=1e-15,dense_output=True)
    T=np.linspace(36000,40000,40000); X=s.sol(T)
    amp=(X[0].max()-X[0].min())/2
    print(f"N0{dN:+.1e}: late U amplitude {amp:.3e}  amp/sqrt|dN| = {amp/np.sqrt(abs(dN)):.3f}")
