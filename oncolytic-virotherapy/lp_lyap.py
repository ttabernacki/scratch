import numpy as np, sympy as sp, itertools, sys
from scipy.integrate import solve_ivp
from scipy.optimize import linprog
exec(open('probe_log.py').read().split("rng=np.random")[0])
N=float(sys.argv[1]) if len(sys.argv)>1 else 1.0
P=eq(N)[0]
U,I,E,V=sp.symbols('U I E V',positive=True)
X=[U,I,E,V]; x=[X[k]/P[k] for k in range(4)]
l1,l2=sp.log(x[0]),sp.log(x[1]); e,v=x[2]-1,x[3]-1; d1,d2=x[0]-1,x[1]-1
base={'L1':l1,'L2':l2,'e':e,'v':v,'d1':d1,'d2':d2}
feats={'vol1':x[0]-1-l1,'vol2':x[1]-1-l2,'vol4':x[3]-1-sp.log(x[3])}
keys=list(base)
for deg in [2,3]:
    for comb in itertools.combinations_with_replacement(keys,deg):
        if 'L1' in comb and 'd1' in comb: continue
        if 'L2' in comb and 'd2' in comb: continue
        feats['*'.join(comb)]=sp.Mul(*[base[k] for k in comb])
f=[U*(1-I-U-V-E), U*V-g*I*E-dI*I, c*I-dE*E, N+al*dI*I-dV*V]
names=list(feats); print(len(names),"features")
dfe=[sum(sp.diff(feats[n],X[k])*f[k] for k in range(4)) for n in names]
grad=sp.lambdify([X],[sp.Matrix([feats[n] for n in names]).jacobian(X).subs({X[k]:P[k] for k in range(4)})],'numpy')
G0=np.array(grad(P)[0],dtype=float)
D=sp.lambdify([X],dfe,'numpy')
def samples(n,seed,tmax=60):
    rng=np.random.default_rng(seed); S=[]
    for k in range(n):
        x0=np.array([10**rng.uniform(-6,0),10**rng.uniform(-9,-1),10**rng.uniform(-2,np.log10(60)),rng.uniform(N/dV,1.5*P[3]+0.5)])
        y0=[np.log(x0[0]),np.log(x0[1]),x0[2],x0[3]]
        s=solve_ivp(rhsl,(0,tmax),y0,args=(N,),method='Radau',jac=jacl,rtol=1e-8,atol=1e-10,dense_output=True)
        T=np.concatenate([np.linspace(0,tmax,150)]); Y=s.sol(T)
        Xs=np.vstack([np.exp(Y[0]),np.exp(Y[1]),Y[2],Y[3]]).T
        Xs=Xs*np.exp(rng.normal(0,0.05,Xs.shape))   # fatten tube
        S.append(Xs)
    return np.vstack(S)
def rho(S):
    z=S/P; return np.sum(np.minimum((z-1)**2,1.0)+0*z,1)
def mat(S): return np.array(D(S.T),dtype=float).T
S=np.vstack([samples(150,1),samples(150,2)])
def solve(S):
    M=mat(S); r=rho(S); keep=r>1e-6; M,r=M[keep],r[keep]
    scale=np.maximum(1,np.abs(M).max(0)); nf=len(names)
    c_=np.zeros(nf+1); c_[-1]=-1
    A=np.hstack([M/scale, r[:,None]])
    Aeq=np.hstack([(G0/scale[:,None]).T,np.zeros((4,1))])
    res=linprog(c_,A_ub=A,b_ub=np.zeros(len(r)),A_eq=Aeq,b_eq=np.zeros(4),bounds=[(-1,1)]*nf+[(None,1)],method='highs')
    return res.x[:nf]/scale, res.x[-1]
for it in range(6):
    w,t=solve(S); print("iter",it,"n",len(S),"t=",t)
    tot=0
    for seed in [100+3*it,101+3*it,102+3*it]:
        S2=samples(150,seed); M2=mat(S2); r2=rho(S2); dW=M2@w
        bad=(dW>-0.0*r2)&(r2>1e-6); tot+=bad.sum()
        S=np.vstack([S,S2[bad]])
        print(f"   held-out {seed}: {bad.sum()}/{len(dW)} bad")
    if tot==0: break
np.save(f'lpw_N{N}.npy',w)
