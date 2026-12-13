# Evaluate sympy expressions (after CSE) in vectorised interval arithmetic (ival.Iv)
import sympy as sp, numpy as np
from fractions import Fraction
from ival import Iv
def const_iv(x):
    f=Fraction(int(x.p),int(x.q)) if isinstance(x,sp.Rational) else Fraction(str(x))
    v=float(f); lo=v if Fraction(v)<=f else np.nextafter(v,-np.inf); hi=v if Fraction(v)>=f else np.nextafter(v,np.inf)
    return Iv(lo,hi)
class Compiled:
    def __init__(s,exprs,syms):
        s.syms=syms; s.rep,s.red=sp.cse(exprs,optimizations='basic')
    def __call__(s,env):
        env=dict(env); cache={}
        def ev(e):
            if e in env: return env[e]
            if e.is_Number: return const_iv(e)
            if e in cache: return cache[e]
            if e.is_Add:
                r=None
                for t in e.args:
                    v=ev(t); r=v if r is None else r+v
            elif e.is_Mul:
                r=None
                for t in e.args:
                    v=ev(t); r=v if r is None else r*v
            elif e.is_Pow:
                b,p=e.args
                if p==2: r=ev(b).sqr()
                elif p.is_Integer and p>0:
                    r=ev(b)
                    for _ in range(int(p)-1): r=r*ev(b)
                elif p==-1: r=Iv(1.0)/ev(b)
                elif p.is_Integer and p<0:
                    q=ev(b)
                    for _ in range(-int(p)-1): q=q*ev(b)
                    r=Iv(1.0)/q
                else: raise ValueError(e)
            elif isinstance(e,sp.exp): r=ev(e.args[0]).exp()
            elif isinstance(e,sp.log): r=ev(e.args[0]).log()
            else: raise ValueError(type(e))
            cache[e]=r; return r
        for sym,ex in s.rep: env[sym]=ev(ex)
        return [ev(e) for e in s.red]
