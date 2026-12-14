"""Polynomial entry function W2(U,I,e,v) (e=E/Emax, v=V/Vmax) on compact D2, with dW2 < 0 on D2 \\ (K u {P0}).
Local conditions at P0=(0,0,0,V0) make dW2 <= -lambda*(U+I+E) - mu*(V-V0)^2 + h.o.t. near P0.
usage: lp_entry2.py N Lk deg seed iters"""
import sys, numpy as np, sympy as sp, itertools
from scipy.optimize import linprog
from scipy.integrate import solve_ivp
exec(open('probe_log.py').read().split("rng=np.random")[0])
N=float(sys.argv[1]); Lk=float(sys.argv[2]); DEGP=int(sys.argv[3]); rng=np.random.default_rng(int(sys.argv[4])); iters=int(sys.argv[5])
src=open('lp_lyap.py').read().split("tag=sys.argv")[0]; argv0=sys.argv; sys.argv=['x',str(N),'T3','2']; exec(src); sys.argv=argv0
wK=np.load('cert_W_N1.npy'); Wfun=lambda S: np.array(FE(S.T),dtype=float).T@wK
eps0=0.001; Imax=1+eps0; V0=N/dV; Vmin=V0*0.999; Vmax=(N+al*dI*Imax)/dV*1.001; Emax=c*Imax/dE*1.001
kap=Vmin/(2*(dI+1)); a_=1-V0
KG=1000.0; CG=KG*np.log(Imax)+(c+KG*Vmax/kap)/(dE+KG)+1.0  # absorbing cut E+KG*lnI<=CG
Us,Is,Es,Vs=sp.symbols('U I E V',real=True); e=Es/Emax; v=Vs/Vmax
mons=[]
for d_ in range(1,DEGP+1):
    for comb in itertools.combinations_with_replacement('uiev',d_):
        mons.append(comb)
sym=dict(u=Us,i=Is,e=e,v=v)
feats=[sp.Mul(*[sym[z] for z in m]) for m in mons]
f=[Us*(1-Is-Us-Vs-Es), Us*Vs-g*Is*Es-dI*Is, c*Is-dE*Es, N+al*dI*Is-dV*Vs]
X4=[Us,Is,Es,Vs]
dF=sp.lambdify([X4],[sum(sp.diff(ft,X4[k])*f[k] for k in range(4)) for ft in feats],'numpy')
# gradient / Hessian rows at P0 for local constraints
P0=np.array([0,0,0,V0])
grad=np.array([[float(sp.diff(ft,x).subs({Us:0,Is:0,Es:0,Vs:V0})) for ft in feats] for x in X4])  # 4 x nf
HVV=np.array([float(sp.diff(ft,Vs,2).subs({Us:0,Is:0,Es:0,Vs:V0})) for ft in feats])
nf=len(feats); print(nf,"features",flush=True)
def M_of(S):
    M=np.array(dF(S.T),dtype=float)
    M=np.array([np.broadcast_to(r,(len(S),)) for r in M]).T
    return M
def psi(S): return np.minimum(1.0, 10*(S[:,0]+S[:,1]+S[:,2]/Emax*100+np.abs(S[:,3]-V0)))
def boxsamp(n):
    lo=[0,0,0,Vmin]; hi=[Imax,Imax,Emax,Vmax]; S=np.empty((n,4))
    for k in range(4):
        u=rng.uniform(lo[k],hi[k],n); lg=np.exp(rng.uniform(np.log(max(lo[k],1e-12*hi[k])),np.log(hi[k]),n))
        S[:,k]=np.where(rng.random(n)<.5,u,lg)
    S=S[(S[:,0]+S[:,1]<=Imax)&(S[:,1]>=kap*S[:,0])]
    S=S[S[:,2]+KG*np.log(np.maximum(S[:,1],1e-300))<=CG]
    keep=np.ones(len(S),bool); pos=(S[:,0]>0)&(S[:,1]>0); keep[pos]=Wfun(S[pos])>Lk-0.5
    return S[keep]
def traj(n):
    out=[]
    for k in range(n):
        x0=boxsamp(50)
        x0=x0[(x0[:,0]>0)&(x0[:,1]>0)][0]
        y0=[np.log(x0[0]),np.log(x0[1]),x0[2],x0[3]]
        s=solve_ivp(rhsl,(0,8000),y0,args=(N,),method='LSODA',jac=jacl,rtol=1e-8,atol=1e-10,dense_output=True)
        T=np.concatenate([np.linspace(0,50,300),np.geomspace(50,s.t[-1],300)]); Y=s.sol(T)
        Xs=np.vstack([np.exp(Y[0]),np.exp(Y[1]),Y[2],Y[3]]).T; out.append(Xs[Wfun(Xs)>Lk-0.5])
    return np.vstack(out)
def solve(S):
    M=M_of(S); r=psi(S); ok=np.all(np.isfinite(M),1)&(r>1e-9); M,r=M[ok],r[ok]
    A=np.hstack([M,r[:,None]]); A/=np.linalg.norm(A,axis=1)[:,None]
    # local P0 conditions (m = margin variable shared with t):
    # W_V=0 ; -W_E*... :  rows <=0 form:  -W_E + t <=0 ; c W_E - dI W_I + t<=0 ; a W_U + V0 W_I + t<=0 ; -W_VV + t<=0
    gU,gI,gE,gV=grad
    loc=[np.append(-gE*Emax,1.0), np.append(c*gE-dI*gI,1.0), np.append(a_*gU+V0*gI,1.0), np.append(-HVV*Vmax**2,1.0)]
    loc=[r_/np.linalg.norm(r_) for r_ in loc]
    Aub=np.vstack([A]+loc); bub=np.zeros(len(Aub))
    Aeq=np.append(gV,0.0)[None]
    cc=np.zeros(nf+1); cc[-1]=-1
    res=linprog(cc,A_ub=Aub,b_ub=bub,A_eq=Aeq,b_eq=[0.0],bounds=[(-1e4,1e4)]*nf+[(None,1)],method='highs')
    if res.x is None: print("LP fail",res.message); sys.exit(1)
    return res.x[:-1],res.x[-1]
S=np.vstack([boxsamp(400000),traj(60)]); print("train",S.shape,flush=True)
for it in range(iters):
    w,t=solve(S); print(f"it {it}: t={t:.3e} n={len(S)}",flush=True)
    T2=boxsamp(1500000); d=M_of(T2)@w; bad=~(d<-0.25*t*psi(T2))
    print(f"   held-out {len(T2)}: violations {bad.sum()}",flush=True)
    np.save(f'lpw2poly_N{N}_d{DEGP}.npy',w)
    if bad.sum()==0: break
    S=np.vstack([S,T2[bad][:20000]])
