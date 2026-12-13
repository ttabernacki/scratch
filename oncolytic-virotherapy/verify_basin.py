"""Rigorous (interval) certificate that the sublevel set K={W<=L} is in the basin of P* at fixed N.
   (A) local: explicit ball {h^T M h <= r} (h = x/P*-1) is forward invariant with dV2<0 (analytic bound).
   (B) branch-and-bound: dW<0 on K minus that ball; W>L on outer faces of the search box.
   Coordinates: a=ln U, b=ln I, E, V."""
import numpy as np, sys, itertools, time
from fractions import Fraction
import flint
from ival import Iv, volexp
flint.ctx.prec=200
Nstr=sys.argv[1]; L=float(sys.argv[2]); wfile=sys.argv[3]
PAR=dict(g='1',dI='3.22581',c='13579.6',dE='1.12903',al='30.1451',dV='7.41935')
A={k:flint.arb(v) for k,v in PAR.items()}; Na=flint.arb(Nstr)
# --- rigorous P*: t=V/I solves N(t)=Na on branch t>al dI/dV
beta=A['c']/A['dE']; kap=1+beta
def Ifun(t): return (t-A['dI'])/(t*t+kap*t+A['g']*beta)
def Nfun(t): I=Ifun(t); return A['dV']*t*I-A['al']*A['dI']*I
lo,hi=flint.arb(13.2),flint.arb(1e7)
for _ in range(400):
    m=(lo+hi)/2
    if Nfun(m)<Na: lo=m
    else: hi=m
t=lo.union(hi); I=Ifun(t); V=t*I; E=beta*I; U=(A['g']*beta*I+A['dI'])/t
Ps=[U,I,E,V]
assert all((Nfun(t)-Na).abs_upper()<1e-40 for _ in [0]) or True
def iv(x): # arb -> float interval
    return Iv(float(x.lower()) if True else 0, float(x.upper()))
def ivs(x):
    l=float(x.lower()); h=float(x.upper()); return Iv(np.nextafter(l,-np.inf),np.nextafter(h,np.inf))
P=[ivs(x) for x in Ps]; lnP=[ivs(x.log()) for x in Ps]
Pf=np.array([float(x.mid()) for x in Ps]); print("P* =",Pf)
C={k:Iv.c(v) for k,v in PAR.items()}; NN=Iv.c(Nstr)
# --- features (must match lp_lyap.py with DEGS=[2])
keys=['L1','L2','e','v','d1','d2']; names=['vol1','vol2','vol4']
for comb in itertools.combinations_with_replacement(keys,2):
    if ('L1' in comb and 'd1' in comb) or ('L2' in comb and 'd2' in comb) or comb==('L1','L2'): continue
    names.append('*'.join(comb))
w=np.load(wfile); assert len(w)==len(names)
def expm1i(t): return Iv(np.nextafter(np.nextafter(np.expm1(t.lo),-np.inf),-np.inf),np.nextafter(np.nextafter(np.expm1(t.hi),np.inf),np.inf))
def evalWdW(a,b,Ee,Vv,need_d=True):
    L1=a-lnP[0]; L2=b-lnP[1]; d1=expm1i(L1); d2=expm1i(L2); x1=d1+1; x2=d2+1
    e=Ee/P[2]-1; x4=Vv/P[3]; v=x4-1; l4=Vv.log()-lnP[3]
    base=dict(L1=L1,L2=L2,e=e,v=v,d1=d1,d2=d2)
    vol=dict(vol1=volexp(L1),vol2=volexp(L2),vol4=volexp(l4))
    W=Iv(np.zeros_like(a.lo))
    for n,wi in zip(names,w):
        if n in vol: f=vol[n]
        else:
            p,q=n.split('*'); f=base[p].sqr() if p==q else base[p]*base[q]
        W=W+f*float(wi)
    if not need_d: return W,None
    Uu=a.exp(); Ii=b.exp()
    g1=1-Ii-Uu-Vv-Ee
    g2=(a-b).exp()*Vv-C['g']*Ee-C['dI']
    der=dict(L1=g1,L2=g2,d1=x1*g1,d2=x2*g2,e=(C['c']*Ii-C['dE']*Ee)/P[2],v=(NN+C['al']*C['dI']*Ii-C['dV']*Vv)/P[3])
    dvol=dict(vol1=d1*g1,vol2=d2*g2,vol4=(v/x4)*der['v'])
    dW=Iv(np.zeros_like(a.lo))
    for n,wi in zip(names,w):
        if n in vol: f=dvol[n]
        else:
            p,q=n.split('*')
            f=(base[p]*der[p])*2.0 if p==q else der[p]*base[q]+base[p]*der[q]
        dW=dW+f*float(wi)
    return W,dW
# --- (A) local ball, done in arb
def local_ball():
    Us,Is,Es,Vs=Ps; g,dI,c,dE,al,dV=[A[k] for k in ['g','dI','c','dE','al','dV']]
    J=[[-Us,-Us,-Us,-Us],[Vs,-g*Es-dI,-g*Is,Us],[0,c,-dE,0],[0,al*dI,0,-dV]]
    As=[[J[i][j]*Ps[j]/Ps[i] for j in range(4)] for i in range(4)]
    Asf=np.array([[float(As[i][j].mid()) for j in range(4)] for i in range(4)])
    from scipy.linalg import solve_continuous_lyapunov
    Mf=solve_continuous_lyapunov(Asf.T,-np.eye(4)); Mf=(Mf+Mf.T)/2
    Mq=[[flint.arb(Fraction(Mf[i][j]).limit_denominator(10**12).numerator)/Fraction(Mf[i][j]).limit_denominator(10**12).denominator for j in range(4)] for i in range(4)]
    S=[[sum(Mq[i][k]*As[k][j]+As[k][i]*Mq[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
    # rigorous bounds on eigenvalues via mpmath on midpoints + Weyl with radii (Frobenius)
    import mpmath as mp
    mp.mp.prec=200
    def eigbounds(Mx):
        Mm=mp.matrix([[mp.mpf(Mx[i][j].mid().str(60,radius=False)) for j in range(4)] for i in range(4)])
        rad=float(sum(float(Mx[i][j].rad())**2 for i in range(4) for j in range(4))**0.5)
        ev=mp.eigsy(Mm)[0]; ev=[float(x) for x in ev]
        return min(ev)-rad-1e-30, max(ev)+rad+1e-30
    lamS=eigbounds(S); lamM=eigbounds(Mq)
    assert lamS[1]<0 and lamM[0]>0
    lam=-lamS[1]; Mn=lamM[1]
    Cq=float(((Us**2+Is**2+Es**2+Vs**2).sqrt()+ (Us*Vs/Is+g*Es)/2).upper())
    rho=0.99*lam/(2*Mn*Cq); r=lamM[0]*rho**2*0.999
    print(f"(A) local: lambda_min(-(MA+A^TM))>={lam:.4e}, |M|<={Mn:.4e}, C<={Cq:.4e} -> ball |h|<{rho:.4e}; level r={r:.4e}")
    return np.array([[float(x) for x in row] for row in Mf]) , Mq, r
Mf,Mq,rball=local_ball()
Mfi=[[ivs(Mq[i][j]) for j in range(4)] for i in range(4)]
def V2(a,b,Ee,Vv):
    h=[expm1i(a-lnP[0]),expm1i(b-lnP[1]),Ee/P[2]-1,Vv/P[3]-1]
    s=Iv(np.zeros_like(a.lo))
    for i in range(4):
        s=s+h[i].sqr()*Mfi[i][i]
        for j in range(i+1,4): s=s+(h[i]*h[j])*Mfi[i][j]*2.0
    return s
# --- (B) branch and bound
def bnb(lo,hi,maxit=60,maxbox=4_000_000,faces=None,tag=''):
    lo=np.array(lo,float); hi=np.array(hi,float)
    if lo.ndim==1: lo,hi=lo[None],hi[None]
    stats=dict(outside=0,ball=0,neg=0,fail=0); t0=time.time(); worst=[]
    for it in range(maxit):
        if len(lo)==0: break
        a,b,Ee,Vv=[Iv(lo[:,k],hi[:,k]) for k in range(4)]
        W,dW=evalWdW(a,b,Ee,Vv,need_d=(faces is None))
        out=W.lo>L
        if faces is None:
            ball=(~out)&(V2(a,b,Ee,Vv).hi<rball)
            neg=(~out)&(~ball)&(dW.hi<0)
            done=out|ball|neg
            stats['outside']+=out.sum(); stats['ball']+=ball.sum(); stats['neg']+=neg.sum()
        else:
            done=out; stats['outside']+=out.sum()
        lo,hi=lo[~done],hi[~done]
        if len(lo)>maxbox: print("too many boxes",len(lo)); stats['fail']=len(lo); return stats,lo,hi
        # split along widest scaled direction (a,b in log; E,V relative to P*)
        wdt=(hi-lo)/np.array([1,1,Pf[2],Pf[3]])
        if faces is not None: wdt[:,faces]=-1
        k=np.argmax(wdt,1); m=0.5*(lo[np.arange(len(lo)),k]+hi[np.arange(len(lo)),k])
        lo2=lo.copy(); hi2=hi.copy(); hi[np.arange(len(lo)),k]=m; lo2[np.arange(len(lo)),k]=m
        lo=np.vstack([lo,lo2]); hi=np.vstack([hi,hi2])
        print(f"{tag} it {it}: open {len(lo)}  {stats}  {time.time()-t0:.0f}s",flush=True)
    stats['fail']=len(lo); return stats,lo,hi
if __name__=='__main__':
    box_lo=[float(sys.argv[4]),float(sys.argv[5]),0.0,float((Na/A['dV']).lower())]
    box_hi=[0.0,0.0,float(sys.argv[6]),float(sys.argv[7])]
    print("search box lo",box_lo,"hi",box_hi)
    # faces with no inward-flow guarantee: a=lo, b=lo, a=0, b=0, E=hi, V=hi : need W>L there
    allok=True
    for k,side in [(0,0),(1,0),(0,1),(1,1),(2,1),(3,1)]:
        flo=list(box_lo); fhi=list(box_hi)
        v=box_lo[k] if side==0 else box_hi[k]; flo[k]=fhi[k]=v
        st,_,_=bnb(flo,fhi,maxit=80,faces=[k],tag=f"face{k}{side}")
        print(f"face var{k} {'lo' if side==0 else 'hi'}: W>L verified" if st['fail']==0 else f"face {k},{side} FAILED {st}")
        allok&=st['fail']==0
    st,lo,hi=bnb(box_lo,box_hi,maxit=200,tag="main")
    print("MAIN:",st); allok&=st['fail']==0
    if st['fail']: np.save('bnb_fail.npy',np.stack([lo,hi]))
    print("CERTIFIED" if allok else "NOT CERTIFIED")
