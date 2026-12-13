"""Branch-and-bound with mean-value (centred) interval forms. usage: verify2.py N L wfile a0 b0 Emax Vmax"""
import sys, numpy as np, sympy as sp, time
argv=sys.argv[:]; import verify_basin as vb
from ival import Iv, volexp
from symival import Compiled
L=vb.L
a,b,E,V=sp.symbols('a b E V'); X=[a,b,E,V]
Us,Is,Es,Vs,lU,lI,lV=sp.symbols('Us Is Es Vs lU lI lV',positive=True)
g,dI,c,dE,al,dV,N=sp.symbols('g dI c dE al dV N',positive=True)
L1=a-lU; L2=b-lI; d1=sp.exp(L1)-1; d2=sp.exp(L2)-1; e=E/Es-1; v=V/Vs-1; l4=sp.log(V)-lV
base=dict(L1=L1,L2=L2,e=e,v=v,d1=d1,d2=d2)
vol=dict(vol1=sp.exp(L1)-1-L1,vol2=sp.exp(L2)-1-L2,vol4=V/Vs-1-l4)
W=0
for n,wi in zip(vb.names,vb.w):
    wq=sp.Rational(*float(wi).as_integer_ratio())
    if n in vol: f=vol[n]
    else: p,q=n.split('*'); f=base[p]*base[q]
    W+=wq*f
g1=1-sp.exp(b)-sp.exp(a)-V-E; g2=sp.exp(a-b)*V-g*E-dI; fE=c*sp.exp(b)-dE*E; fV=N+al*dI*sp.exp(b)-dV*V
Wg=[sp.diff(W,x) for x in X]
dW=Wg[0]*g1+Wg[1]*g2+Wg[2]*fE+Wg[3]*fV
dWg=[sp.diff(dW,x) for x in X]
t0=time.time()
CW=Compiled([W]+Wg,X); CD=Compiled([dW]+dWg,X); print("compiled",time.time()-t0,"s",flush=True)
consts={Us:vb.P[0],Is:vb.P[1],Es:vb.P[2],Vs:vb.P[3],lU:vb.lnP[0],lI:vb.lnP[1],lV:vb.lnP[3],
        g:vb.C['g'],dI:vb.C['dI'],c:vb.C['c'],dE:vb.C['dE'],al:vb.C['al'],dV:vb.C['dV'],N:vb.NN}
def inter(x,y): return Iv(np.maximum(x.lo,y.lo),np.minimum(x.hi,y.hi))
def mvf(Cmp,lo,hi):
    box=[Iv(lo[:,k],hi[:,k]) for k in range(4)]; m=0.5*(lo+hi)
    full=Cmp({**consts,**dict(zip(X,box))})
    mid=Cmp({**consts,**dict(zip(X,[Iv(m[:,k]) for k in range(4)]))})[0]
    r=mid
    for k in range(4): r=r+full[1+k]*Iv(lo[:,k]-m[:,k],hi[:,k]-m[:,k])
    return inter(full[0],r)
def bnb(lo,hi,maxit,faces=None,tag='',maxbox=3_000_000):
    lo=np.atleast_2d(np.array(lo,float)); hi=np.atleast_2d(np.array(hi,float))
    st=dict(outside=0,ball=0,neg=0); t0=time.time()
    for it in range(maxit):
        if len(lo)==0: break
        done=np.zeros(len(lo),bool)
        for s0 in range(0,len(lo),200000):
            sl=slice(s0,s0+200000); l,h=lo[sl],hi[sl]
            Wb=mvf(CW,l,h); out=Wb.lo>L; d=out.copy()
            if faces is None:
                bx=[Iv(l[:,k],h[:,k]) for k in range(4)]
                ball=(~out)&(vb.V2(*bx).hi<vb.rball)
                rest=~(out|ball)
                neg=np.zeros(len(l),bool)
                if rest.any():
                    dWb=mvf(CD,l[rest],h[rest]); neg[np.where(rest)[0][dWb.hi<0]]=True
                st['ball']+=ball.sum(); st['neg']+=neg.sum(); d=out|ball|neg
            st['outside']+=out.sum(); done[sl]=d
        lo,hi=lo[~done],hi[~done]
        if len(lo)>maxbox: print(tag,"too many boxes",len(lo),flush=True); break
        if len(lo)==0: break
        wdt=(hi-lo)/np.array([1,1,vb.Pf[2],vb.Pf[3]])
        if faces is not None: wdt[:,faces]=-1
        k=np.argmax(wdt,1); i=np.arange(len(lo)); mm=0.5*(lo[i,k]+hi[i,k])
        lo2=lo.copy(); hi2=hi.copy(); hi[i,k]=mm; lo2[i,k]=mm
        lo=np.vstack([lo,lo2]); hi=np.vstack([hi,hi2])
        if it%4==0 or len(lo)>100000: print(f"{tag} it {it}: open {len(lo)} {st} {time.time()-t0:.0f}s",flush=True)
    return st,lo,hi
if __name__=='__main__':
    box_lo=[float(argv[4]),float(argv[5]),0.0,float(vb.Na.lower()/vb.A['dV'].upper())*(1-1e-12)]
    box_lo[3]=float((vb.Na/vb.A['dV']).lower())
    box_hi=[0.0,0.0,float(argv[6]),float(argv[7])]
    print("box",box_lo,box_hi,flush=True); ok=True
    for k,side in [(0,0),(1,0),(0,1),(1,1),(2,1),(3,1)]:
        flo=list(box_lo); fhi=list(box_hi); val=box_lo[k] if side==0 else box_hi[k]; flo[k]=fhi[k]=val
        st,l,h=bnb(flo,fhi,90,faces=[k],tag=f"face{k}{side}")
        r=len(l)==0; ok&=r; print(f"face var{k} {'lo' if side==0 else 'hi'}: {'W>L verified' if r else 'FAILED'} {st}",flush=True)
    st,l,h=bnb(box_lo,box_hi,200,tag='main')
    r=len(l)==0; ok&=r; print("MAIN",st,"open",len(l))
    if not r: np.save('bnb_fail.npy',np.stack([l,h]))
    print("CERTIFIED" if ok else "NOT CERTIFIED")
