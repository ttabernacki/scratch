import sympy as sp, numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
g,dI,c,dE,al,dV = 1,3.22581,13579.6,1.12903,30.1451,7.41935
def rhs(t,x,N):
    U,I,E,V=x
    return [U*(1-I-U)-U*V-U*E, U*V-g*I*E-dI*I, c*I-dE*E, N+al*dI*I-dV*V]
def jac(x,N):
    U,I,E,V=x
    return np.array([[1-I-2*U-V-E,-U,-U,-U],[V,-g*E-dI,-g*I,U],[0,c,-dE,0],[0,al*dI,0,-dV]])
def eq(N):
    # E=cI/dE ; V=(N+al dI I)/dV ; I-eq: U V = I(g E + dI) ; U-eq: 1-I-U-V-E=0
    def F(I):
        E=c*I/dE; V=(N+al*dI*I)/dV; U=1-I-V-E
        return U*V-I*(g*E+dI)
    # bracket I in (0, Imax) where U>0
    Is=np.logspace(-14,0,4000); vals=[F(i) for i in Is]
    roots=[]
    for a,b,fa,fb in zip(Is[:-1],Is[1:],vals[:-1],vals[1:]):
        if fa*fb<0: roots.append(brentq(F,a,b,xtol=1e-18))
    out=[]
    for I in roots:
        E=c*I/dE; V=(N+al*dI*I)/dV; U=1-I-V-E
        if U>0: out.append(np.array([U,I,E,V]))
    return out
def rh(N):
    P=eq(N)[0]; J=jac(P,N); co=np.poly(J); a3,a2,a1,a0=co[1:]
    return a3*a2*a1-a1**2-a3**2*a0, P, np.linalg.eigvals(J)
for N in [1e-4,5e-4,8e-4,8.2e-4,1e-3,1e-2,0.1,1,5,7]:
    eqs=eq(N); h,P,ev=rh(N)
    print(f"N={N:g} #eq={len(eqs)} P*={P} RH={h:.3e} maxRe={max(ev.real):.3e}")
N0=brentq(lambda N: rh(N)[0],5e-4,1e-3,xtol=1e-14); print("N0=",N0)
for N in [5e-4, 2e-3, 0.5]:
    P=eq(N)[0]; x0=P*np.array([1.3,0.7,0.8,1.2])
    s=solve_ivp(rhs,(0,3000),x0,args=(N,),method='LSODA',rtol=1e-10,atol=1e-14,dense_output=True)
    T=np.linspace(2000,3000,20000); X=s.sol(T)
    print(f"N={N}: late U range [{X[0].min():.3e},{X[0].max():.3e}]  P*U={P[0]:.3e}  status={s.status} nfev={s.nfev}")
