"""Rigorous check that dW2 <= -eta on D2 \\ K, K={W<=Lk} certified basin. Variables (I, rho=U/I, E, V).
usage: verify_entry.py N Lk eta"""
import sys, numpy as np, sympy as sp, time
argv=sys.argv[:]; Lk=float(argv[2]); eta=float(argv[3])
sys.argv=['verify2.py',argv[1],argv[2],'cert_W_N1.npy']
import verify_basin as vb
exec(open('verify2.py').read().split("def bnb(")[0].split("argv=sys.argv[:]; import verify_basin as vb")[1])
from ival import Iv
from symival import Compiled
# ---------- W2 features (must match lp_entry.py restricted set)
Is_,rho,E_,V_=sp.symbols('I rho E V',positive=True); Xe=[Is_,rho,E_,V_]
U_=rho*Is_
gS,dIS,cS,dES,alS,dVS,NS=g,dI,c,dE,al,dV,N   # symbols from verify2
fU=U_*(1-Is_-U_-V_-E_); fI=U_*V_-gS*Is_*E_-dIS*Is_; fE=cS*Is_-dES*E_; fV=NS+alS*dIS*Is_-dVS*V_
g1=1-Is_-U_-V_-E_; g2=rho*V_-gS*E_-dIS
UU,II,EE,VV=sp.symbols('UU II EE VV')
poly={'U':UU,'I':II,'E':EE,'V':VV,'E2':EE**2,'V2':VV**2,'UE':UU*EE,'IE':II*EE,'UV':UU*VV,'IV':II*VV,'EV':EE*VV,
      'U2':UU**2,'I2':II**2,'UI':UU*II,'IE2':II*EE**2,'UE2':UU*EE**2,'EV2':EE*VV**2,'E2V':EE**2*VV,'V3':VV**3,'E3':EE**3}
nm=['lnU','lnI','U','I','E','V','lnV','lnE1','E2','V2','UE','IE','UV','IV','EV','U2','I2','UI','IE2','UE2','EV2','E2V','V3','E3']
w2=np.load('cert_W2_N1.npy'); assert len(w2)==len(nm)
sub={UU:U_,II:Is_,EE:E_,VV:V_}
dW2=0
for n,wi in zip(nm,w2):
    q=sp.Rational(*float(wi).as_integer_ratio())
    if n=='lnU': d=g1
    elif n=='lnI': d=g2
    elif n=='lnV': d=fV/V_
    elif n=='lnE1': d=fE/(1+E_)
    else:
        p=poly[n]; d=(sp.diff(p,UU)*fU+sp.diff(p,II)*fI+sp.diff(p,EE)*fE+sp.diff(p,VV)*fV).subs(sub)
    dW2+=q*d
dW2=sp.expand(dW2)
CE=Compiled([dW2]+[sp.diff(dW2,x) for x in Xe],Xe)
cE={g:vb.C['g'],dI:vb.C['dI'],c:vb.C['c'],dE:vb.C['dE'],al:vb.C['al'],dV:vb.C['dV'],N:vb.NN}
def mvfE(lo,hi):
    box=[Iv(lo[:,k],hi[:,k]) for k in range(4)]; m=0.5*(lo+hi)
    full=CE({**cE,**dict(zip(Xe,box))}); mid=CE({**cE,**dict(zip(Xe,[Iv(m[:,k]) for k in range(4)]))})[0]
    r=mid
    for k in range(4): r=r+full[1+k]*Iv(lo[:,k]-m[:,k],hi[:,k]-m[:,k])
    return inter(full[0],r)
# ---------- domain D2 (rigorous, with margins)
Na=vb.Na; A=vb.A
kap=float(((Na/A['dV'])*0.999/(2*(A['dI']+1))).lower())      # kappa = Vmin/(2(dI+1)), Vmin slightly below N/dV
Vmin=float((Na/A['dV']).lower())*0.999
Vmax=float(((Na+A['al']*A['dI']*flint_one*1.02) if False else 0) or 0)
import flint
Vmax=float(((Na+A['al']*A['dI']*flint.arb('1.02'))/A['dV']).upper())*1.001
Emax=float((A['c']*flint.arb('1.02')/A['dE']).upper())*1.001
Imax=1.02; rmax=1.0/kap
print(f"D2: I<= {Imax}, U+I<= {Imax}, rho<= {rmax:.4f}, E<= {Emax:.2f}, V in [{Vmin:.6f},{Vmax:.4f}]",flush=True)
NdV=float((Na/A['dV']).upper())
box_lo=np.array([0.0,0.0,0.0,Vmin]); box_hi=np.array([Imax,rmax,Emax,Vmax])
stack=[(box_lo[None].copy(),box_hi[None].copy())]
st=dict(infeasible=0,inK=0,neg=0,tiny=0); t0=time.time(); fails=[]; nproc=0
def classify(l,h):
    infe=(l[:,1]*l[:,0]+l[:,0])>Imax
    inK=np.zeros(len(l),bool)
    cand=(~infe)&(l[:,0]>0)&(l[:,1]>0)&(l[:,3]>=NdV)
    if cand.any():
        ll,hh=l[cand],h[cand]
        a_lo=np.nextafter(np.log(ll[:,1])+np.log(ll[:,0]),-np.inf)-1e-12; a_hi=np.nextafter(np.log(hh[:,1])+np.log(hh[:,0]),np.inf)+1e-12
        b_lo=np.nextafter(np.log(ll[:,0]),-np.inf)-1e-12; b_hi=np.nextafter(np.log(hh[:,0]),np.inf)+1e-12
        Lb=np.column_stack([a_lo,b_lo,ll[:,2],ll[:,3]]); Hb=np.column_stack([a_hi,b_hi,hh[:,2],hh[:,3]])
        inbox=(Hb[:,0]<=0)&(Hb[:,1]<=0)&(Lb[:,0]>=-200)&(Lb[:,1]>=-200)&(Hb[:,2]<=20)&(Hb[:,3]<=1.5)
        Wb=mvf(CW,Lb,Hb); inK[np.where(cand)[0][inbox&(Wb.hi<=Lk)]]=True
    rest=~(infe|inK); neg=np.zeros(len(l),bool)
    if rest.any():
        d=mvfE(l[rest],h[rest]); neg[np.where(rest)[0][d.hi<-eta]]=True
    st['infeasible']+=infe.sum(); st['inK']+=inK.sum(); st['neg']+=neg.sum()
    return infe|inK|neg
def split(lo,hi):
    wd=np.column_stack([(hi[:,0]-lo[:,0])/np.maximum(lo[:,0],1e-4*Imax),(hi[:,1]-lo[:,1])/np.maximum(lo[:,1],1e-3),
                        (hi[:,2]-lo[:,2])/np.maximum(lo[:,2],1.0),(hi[:,3]-lo[:,3])/np.maximum(lo[:,3],1e-3)*3])
    k=np.argmax(wd,1); i=np.arange(len(lo))
    cut=np.where(lo[i,k]>0, np.sqrt(np.maximum(lo[i,k],1e-300)*hi[i,k]), 0.5*(lo[i,k]+hi[i,k]))
    cut=np.where((lo[i,k]>0)&(hi[i,k]/np.maximum(lo[i,k],1e-300)<4), 0.5*(lo[i,k]+hi[i,k]), cut)
    cut=np.where(lo[i,k]==0, hi[i,k]*np.where(hi[i,k]>1e-30,1e-3,0.5), cut)
    lo2=lo.copy(); hi2=hi.copy(); hi[i,k]=cut; lo2[i,k]=cut
    tiny=wd.max(1)<1e-7
    return np.vstack([lo,lo2]),np.vstack([hi,hi2]),tiny
while stack:
    lo,hi=stack.pop()
    if len(lo)>200000:
        stack.append((lo[200000:],hi[200000:])); lo,hi=lo[:200000],hi[:200000]
    done=classify(lo,hi); nproc+=len(lo)
    lo,hi=lo[~done],hi[~done]
    if len(lo)==0: continue
    l2,h2,tiny=split(lo,hi)
    if tiny.any():
        st['tiny']+=tiny.sum(); fails.append(lo[tiny])
        keep=np.concatenate([~tiny,~tiny]); l2,h2=l2[keep],h2[keep]
    stack.append((l2,h2))
    if nproc%2_000_000<200000: print(f"processed {nproc} stack {sum(len(x[0]) for x in stack)} {st} {time.time()-t0:.0f}s",flush=True)
lo=np.vstack(fails) if fails else np.zeros((0,4))
print("RESULT",st,"open",len(lo))
if len(lo): np.save('/tmp/claude-0/s/621562928477/scratchpad/entry_fail.npy',np.stack([lo,hi]))
print("CERTIFIED" if len(lo)==0 else "NOT CERTIFIED")
