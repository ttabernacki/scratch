exec(open('step1.py').read().split("import pickle")[0])
tp=tmin+1
for nm,ex in [("U",U),("I",I),("V",V),("dN/dt",sp.diff(N,t)),("a3",a3),("a2",a2),("a1",a1),("a0",a0)]:
    print(nm,"sign at tmin+1:",sp.sign(ex.subs(t,tp)))
# exact denominators of RH factors: confirm no pole at tmin itself and positivity near
n,d=sp.fraction(sp.factor(RH)); Pn=sp.Poly(sp.expand(n),t)
# root count on (tmin,oo) via Sturm independent check
print("count_roots(tmin, 1e30):", Pn.count_roots(tmin, 10**30), " sqf:", sp.Poly(sp.gcd(Pn,Pn.diff(t)),t).degree()==0)
lo,hi=R(14),R(15)
for _ in range(80):
    m=(lo+hi)/2
    if sp.sign(Pn.eval(lo))*sp.sign(Pn.eval(m))<=0: hi=m
    else: lo=m
Nlo,Nhi=N.subs(t,lo),N.subs(t,hi)
print("t0 in [%.20f, %.20f]"%(float(lo),float(hi)))
print("N0 in [%s, %s]"%(sp.N(Nlo,25),sp.N(Nhi,25)))
import pickle; pickle.dump((lo,hi),open('t0.pkl','wb'))
