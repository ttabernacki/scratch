import sympy as sp
from sympy import Rational as R
g,dI,c,dE,al,dV = R(1),R(322581,100000),R(135796,10),R(112903,100000),R(301451,10000),R(741935,100000)
t=sp.symbols('t',positive=True)
beta=c/dE; kappa=1+beta
I=sp.together((t-dI)/(t**2+kappa*t+g*beta))
V=sp.together(t*I); E=sp.together(beta*I); U=sp.together(1-I-E-V)
N=sp.together(dV*V-al*dI*I)
# sanity: equilibrium equations vanish identically
eqs=[U*(1-I-U)-U*V-U*E, U*V-g*I*E-dI*I, c*I-dE*E]
print("eq residuals:",[sp.simplify(e) for e in eqs])
J=sp.Matrix([[1-I-2*U-V-E,-U,-U,-U],[V,-g*E-dI,-g*I,U],[0,c,-dE,0],[0,al*dI,0,-dV]])
lam=sp.symbols('lam')
cp=sp.Poly(sp.expand(sp.together((lam*sp.eye(4)-J).det())*1), lam)
coeffs=[sp.together(cf) for cf in cp.all_coeffs()]
lead=coeffs[0]; a3,a2,a1,a0=[sp.together(cf/lead) for cf in coeffs[1:]]
RH=sp.together(a3*a2*a1-a1**2-a3**2*a0)
num,den=sp.fraction(sp.factor(RH))
tmin=al*dI/dV
print("t_min =",tmin, float(tmin))
def roots_on(expr,name):
    n,d=sp.fraction(sp.factor(sp.together(expr)))
    P=sp.Poly(sp.expand(n),t); D=sp.Poly(sp.expand(d),t)
    # count real roots of numerator and denominator in (tmin, oo) exactly
    rn=[r for r in P.intervals() if r[0][1]>tmin]  # isolating intervals (rational, exact)
    rd=[r for r in D.intervals() if r[0][1]>tmin]
    print(f"{name}: num deg {P.degree()}, roots>tmin isolating: {[(float(a),float(b),m) for (a,b),m in rn]}; den roots>tmin: {[(float(a),float(b)) for (a,b),m in rd]}")
    return P,D,rn
import pickle
for nm,ex in [("U",U),("I",I),("dN/dt",sp.diff(N,t)),("a3",a3),("a2",a2),("a1",a1),("a0",a0)]:
    roots_on(ex,nm)
P,D,rn=roots_on(RH,"RH")
# sign of RH just above tmin and at large t
for tv in [tmin+R(1,1000), 10**6]:
    print("RH sign at",float(tv),sp.sign(RH.subs(t,tv)))
print("N at tmin+, inf:", float(N.subs(t,tmin)), sp.limit(N,t,sp.oo))
pickle.dump(dict(RHnum=P.as_expr(),rn=rn),open("step1.pkl","wb"))
