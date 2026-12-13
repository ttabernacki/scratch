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
DEGS=[int(d) for d in (sys.argv[3] if len(sys.argv)>3 else "23")]
for deg in DEGS:
    for comb in itertools.combinations_with_replacement(keys,deg):
        if 'L1' in comb and 'd1' in comb: continue
        if comb==('L1','L2'): continue
        if 'L2' in comb and 'd2' in comb: continue
        feats['*'.join(comb)]=sp.Mul(*[base[k] for k in comb])
f=[U*(1-I-U-V-E), U*V-g*I*E-dI*I, c*I-dE*E, N+al*dI*I-dV*V]
names=list(feats); print(len(names),"features")
dfe=[sum(sp.diff(feats[n],X[k])*f[k] for k in range(4)) for n in names]
grad=sp.lambdify([X],[sp.Matrix([feats[n] for n in names]).jacobian(X).subs({X[k]:P[k] for k in range(4)})],'numpy')
G0=np.array(grad(P)[0],dtype=float)
D=sp.lambdify([X],dfe,'numpy')
SP='/tmp/claude-0/s/621562928477/scratchpad/'
FE=sp.lambdify([X],[feats[n] for n in names],'numpy')
_rz=np.random.default_rng(42); Z=np.exp(_rz.uniform(-25,8,size=(300000,4)))*P
Z[:,3]=np.maximum(Z[:,3],N/dV); Z=Z[(Z[:,0]<=1)&(Z[:,1]<=1)&(Z[:,2]<=c/dE)&(Z[:,3]<=(N+al*dI)/dV)]
def PSI(S):
    z=S/P; return np.sum(z-1-np.log(z),1)
def rho(S):
    z=S/P; return np.sum(np.minimum((z-1)**2,1.0),1)
def mat(S): return np.array(D(S.T),dtype=float).T
def solve(S):
    M=mat(S); r=rho(S); keep=(r>1e-6)&np.all(np.isfinite(M),1); M,r=M[keep],r[keep]
    global SCALE
    if 'SCALE' not in globals(): SCALE=np.maximum(1,np.abs(M).max(0))
    scale=SCALE; nf=len(names)
    c_=np.zeros(nf+1); c_[-1]=-1
    A=np.hstack([M/scale, r[:,None]]); A=A/np.linalg.norm(A,axis=1)[:,None]
    Aeq=np.hstack([(G0/scale[:,None]).T,np.zeros((4,1))])
    # coercivity: W(z) >= 1e-3*psi(z) on a wide set of the domain
    Fz=FE(Z.T); Fz=np.array(Fz,dtype=float).T/scale; psi=PSI(Z)
    Ac=np.hstack([-Fz, np.zeros((len(Z),1))]); bc=-1e-3*psi
    nr=np.linalg.norm(Ac,axis=1); Ac/=nr[:,None]; bc/=nr
    A=np.vstack([A,Ac]); bub=np.concatenate([np.zeros(len(r)),bc])
    res=linprog(c_,A_ub=A,b_ub=bub,A_eq=Aeq,b_eq=np.zeros(4),bounds=[((1e-4 if names[k] in ('L1*L1','L2*L2') else -1)/scale[k]*0+ (1e-4 if names[k] in ('L1*L1','L2*L2') else -1),1) for k in range(nf)]+[(None,1)],method='highs')
    if res.x is None: print('LP fail',res.status,res.message,flush=True); return None,None
    return res.x[:nf]/scale, res.x[-1]
tag=sys.argv[2] if len(sys.argv)>2 else 'S1'
S=np.vstack([np.load(SP+f'{tag}_1.npy'),np.load(SP+f'{tag}_2.npy')])
tests=[np.load(SP+f'{tag}_{k}.npy') for k in range(3,9)]
for it in range(len(tests)):
    w,t=solve(S); print("iter",it,"n",len(S),"t=",t,flush=True)
    bads=[]
    for S2 in tests[it:]:
        dW=mat(S2)@w; r2=rho(S2); bad=(dW>0)&(r2>1e-6); bads.append(bad.sum())
    print("   bad counts on remaining test sets:",bads,flush=True)
    if sum(bads)==0: break
    S2=tests[it]; dW=mat(S2)@w; r2=rho(S2); S=np.vstack([S,S2[(dW>0)&(r2>1e-6)]])
np.save(f'lpw_N{N}_d{"".join(map(str,DEGS))}.npy',w); print("names",names)
