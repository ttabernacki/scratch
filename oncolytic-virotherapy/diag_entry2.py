import sys,numpy as np
sys.argv=['lp_entry2.py','1.0','7','4','1','0']
exec(open('lp_entry2.py').read().split("S=np.vstack([boxsamp(400000)")[0])
import time; t0=time.time()
S=np.vstack([boxsamp(60000),traj(10)]); print("train",S.shape,flush=True)
for it in range(8):
    w,t=solve(S); print(f"it {it}: t={t:.3e} n={len(S)} {time.time()-t0:.0f}s",flush=True)
    T2=boxsamp(400000); d=M_of(T2)@w; bad=~(d<-0.25*t*psi(T2))
    print("viol",bad.sum(),flush=True)
    if bad.sum(): 
        B=T2[bad]; np.set_printoptions(precision=4,suppress=False,linewidth=150)
        print(B[np.argsort(-d[bad])][:15]); print("min/max per coord",B.min(0),B.max(0))
    if t<=0 or bad.sum()==0: break
    S=np.vstack([S,T2[bad][:5000]])
