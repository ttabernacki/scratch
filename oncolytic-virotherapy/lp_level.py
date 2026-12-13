# Enlarge the certified sublevel set: cutting-plane over wide random points inside {W<=L}
import sys
Nn=sys.argv[1]; tag=sys.argv[2]; Ltarget=float(sys.argv[3])
src=open('lp_lyap.py').read().split("tag=sys.argv")[0]
sys.argv=['x',Nn,tag,'2']; exec(src)
Wfe=lambda w,S: np.array(FE(S.T),dtype=float).T@w
rng=np.random.default_rng(11)
def wide(n):
    Z2=np.exp(rng.uniform(-12,6,size=(n,4)))*P
    Z2[:,3]=np.maximum(Z2[:,3],N/dV)
    return Z2[(Z2[:,0]<=1)&(Z2[:,1]<=1)&(Z2[:,2]<=c/dE)&(Z2[:,3]<=(N+al*dI)/dV)]
S=np.vstack([np.load(SP+f'{tag}_{k}.npy') for k in (1,2)])
for it in range(12):
    w,t=solve(S)
    Zt=wide(1500000); Wz=Wfe(w,Zt); dz=mat(Zt)@w; m=PSI(Zt)>1e-4
    # largest level with no violation
    bad=m&(dz>0); Lok=Wz[bad].min() if bad.any() else np.inf
    print(f"it {it}: t={t:.3e}  n={len(S)}  dW<0 holds on sampled {{W<{Lok:.3f}}}",flush=True)
    if Lok>=Ltarget: break
    add=Zt[bad&(Wz<=Ltarget)]
    S=np.vstack([S,add[:2000]])
np.save(f'lpw_N{N}_lev.npy',w)
