# LP search for an "entry" function W2 with dW2 <= -t on D_abs \ {W<=Lk}
import sys, numpy as np, sympy as sp, itertools
from scipy.optimize import linprog
from scipy.integrate import solve_ivp
exec(open('probe_log.py').read().split("rng=np.random")[0])
N=float(sys.argv[1]); Lk=float(sys.argv[2])
src=open('lp_lyap.py').read().split("tag=sys.argv")[0]; argv0=sys.argv; sys.argv=['x',str(N),'T3','2']; exec(src); sys.argv=argv0
wK=np.load('cert_W_N1.npy'); Wfun=lambda S: np.array(FE(S.T),dtype=float).T@wK
U,I,E,V=X
Emax=c/dE*1.001; Vmax=(N+al*dI)/dV*1.001; Vmin=N/dV
lnU,lnI=sp.log(U),sp.log(I)
cand={'lnU':lnU,'lnI':lnI,'U':U,'I':I,'E':E,'V':V,'lnV':sp.log(V),'lnE1':sp.log(1+E),
      'E2':E**2,'V2':V**2,'UE':U*E,'IE':I*E,'UV':U*V,'IV':I*V,'EV':E*V,'U2':U**2,'I2':I**2,'UI':U*I,
      'IE2':I*E**2,'UE2':U*E**2,'EV2':E*V**2,'E2V':E**2*V,'V3':V**3,'E3':E**3}
import itertools as _it
for _deg in (2,3):
    for _c in _it.combinations_with_replacement('UIEV',_deg):
        _k='m_'+''.join(_c)
        cand[_k]=sp.Mul(*[dict(U=U,I=I,E=E,V=V)[z] for z in _c])
cand['lnUI']=sp.log(U+I)
if len(sys.argv)>5 and sys.argv[5]=='full':
    cand.update({'lnUE':lnU*E,'lnIE':lnI*E,'lnUV':lnU*V,'lnIV':lnI*V,'lnU_lnI':lnU*lnI,'lnU2':lnU**2,'lnI2':lnI**2})
nm=list(cand); f=[U*(1-I-U-V-E), U*V-g*I*E-dI*I, c*I-dE*E, N+al*dI*I-dV*V]
dcand=sp.lambdify([X],[sp.simplify(sum(sp.diff(cand[n],X[k])*f[k] for k in range(4))) for n in nm],'numpy')
vcand=sp.lambdify([X],[cand[n] for n in nm],'numpy')
rng=np.random.default_rng(int(sys.argv[3]) if len(sys.argv)>3 else 0)
def wide(n):
    U_=10**rng.uniform(-300,0,n); kap=Vmin/(2*(dI+1)); I_=np.minimum(1-U_,kap*U_*10**rng.uniform(0,300,n)); E_=np.where(rng.random(n)<.5,10**rng.uniform(-8,np.log10(Emax),n),rng.uniform(0,Emax,n))
    V_=np.where(rng.random(n)<.5,Vmin+10**rng.uniform(-8,np.log10(Vmax-Vmin),n),rng.uniform(Vmin,Vmax,n))
    S=np.column_stack([U_,I_,E_,V_]); return S[Wfun(S)>Lk-0.5]
def boxsamp(n,Imax=1.001):
    kap=Vmin/(2*(dI+1)); lo=[0,0,0,Vmin]; hi=[Imax,1/kap,Emax,Vmax]; S=np.empty((n,4))
    for k in range(4):
        u=rng.uniform(lo[k],hi[k],n); lg=np.exp(rng.uniform(np.log(max(lo[k],1e-14*hi[k])),np.log(hi[k]),n)); S[:,k]=np.where(rng.random(n)<.5,u,lg)
    S=S[(S[:,1]*S[:,0]+S[:,0])<=Imax]; X=np.column_stack([S[:,1]*S[:,0],S[:,0],S[:,2],S[:,3]])
    X=X[(X[:,0]>0)&(X[:,1]>0)]
    return X[Wfun(X)>Lk-0.5]
def traj(n):
    out=[]
    for k in range(n):
        x0=wide(1)
        while len(x0)==0: x0=wide(1)
        x0=x0[0]; y0=[np.log(x0[0]),np.log(x0[1]),x0[2],x0[3]]
        s=solve_ivp(rhsl,(0,8000),y0,args=(N,),method='LSODA',jac=jacl,rtol=1e-8,atol=1e-10,dense_output=True)
        T=np.concatenate([np.linspace(0,50,300),np.geomspace(50,s.t[-1],300)]); Y=s.sol(T)
        Xs=np.vstack([np.exp(Y[0]),np.exp(Y[1]),Y[2],Y[3]]).T; out.append(Xs[Wfun(Xs)>Lk-0.5])
    return np.vstack(out)
def M_of(S): return np.array(dcand(S.T),dtype=float).T
S=np.vstack([wide(200000),boxsamp(300000),traj(100)]); print("train",S.shape,flush=True)
for it in range(int(sys.argv[4]) if len(sys.argv)>4 else 8):
    M=M_of(S); ok=np.all(np.isfinite(M),1); M=M[ok]
    nr=np.linalg.norm(M,axis=1); A=np.hstack([M/nr[:,None],1/nr[:,None]])
    cc=np.zeros(len(nm)+1); cc[-1]=-1
    res=linprog(cc,A_ub=A,b_ub=np.zeros(len(M)),bounds=[(-1e5,1e5)]*len(nm)+[(None,1)],method='highs')
    w2,t=res.x[:-1],res.x[-1]; print(f"it {it}: t={t:.3e}",flush=True)
    T2=np.vstack([wide(800000),boxsamp(1200000),traj(30)]); d=M_of(T2)@w2; bad=~(d<-0.5*t)
    print(f"   held-out {len(T2)}: violations {bad.sum()}",flush=True)
    if bad.sum()==0: break
    S=np.vstack([S,T2[bad][:5000]]); np.save("lpw2_entry_r3.npy",w2)
print({n:round(x,6) for n,x in zip(nm,w2) if abs(x)>1e-7})
np.save('lpw2_entry_r3.npy',w2); print('names',nm)
