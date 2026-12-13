# generate trajectory samples (log coords, LSODA, per-trajectory step cap) in parallel
import numpy as np, sys
from multiprocessing import Pool
from scipy.integrate import solve_ivp
exec(open('probe_log.py').read().split("rng=np.random")[0])
N=float(sys.argv[1]); seed0=int(sys.argv[2]); n=int(sys.argv[3]); out=sys.argv[4]; t0=float(sys.argv[5]) if len(sys.argv)>5 else 0.0
P=eq(N)[0]; tmax=60
def one(seed):
    rng=np.random.default_rng(seed)
    x0=np.array([10**rng.uniform(-6,0),10**rng.uniform(-9,-1),10**rng.uniform(-2,np.log10(60)),rng.uniform(N/dV,1.5*P[3]+0.5)])
    y0=[np.log(x0[0]),np.log(x0[1]),x0[2],x0[3]]
    s=solve_ivp(rhsl,(0,tmax),y0,args=(N,),method='LSODA',jac=jacl,rtol=1e-8,atol=1e-10,dense_output=True)
    if s.status!=0: return np.zeros((0,4))
    Y=s.sol(np.linspace(t0,tmax,150)); Xs=np.vstack([np.exp(Y[0]),np.exp(Y[1]),Y[2],Y[3]]).T
    return Xs*np.exp(rng.normal(0,0.05,Xs.shape))
if __name__=='__main__':
    with Pool(4) as p: R=p.map(one,range(seed0,seed0+n))
    S=np.vstack(R); np.save(out,S); print(out,S.shape)
