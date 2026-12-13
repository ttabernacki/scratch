# Minimal vectorised interval arithmetic in numpy with outward rounding (1-2 ulp widening per op).
import numpy as np
INF=np.inf
def _dn(x,k=1):
    for _ in range(k): x=np.nextafter(x,-INF)
    return x
def _up(x,k=1):
    for _ in range(k): x=np.nextafter(x,INF)
    return x
class Iv:
    __slots__=('lo','hi')
    def __init__(s,lo,hi=None):
        lo=np.asarray(lo,dtype=float); hi=lo if hi is None else np.asarray(hi,dtype=float)
        s.lo,s.hi=lo,hi
    @staticmethod
    def c(x): # rigorous enclosure of a decimal/float constant given as string or float
        if isinstance(x,str):
            from fractions import Fraction
            f=Fraction(x); v=float(f)
            lo=v if Fraction(v)<=f else _dn(v); hi=v if Fraction(v)>=f else _up(v)
            return Iv(lo,hi)
        return Iv(x,x)
    def __add__(s,o):
        o=o if isinstance(o,Iv) else Iv(o); return Iv(_dn(s.lo+o.lo),_up(s.hi+o.hi))
    __radd__=__add__
    def __neg__(s): return Iv(-s.hi,-s.lo)
    def __sub__(s,o):
        o=o if isinstance(o,Iv) else Iv(o); return Iv(_dn(s.lo-o.hi),_up(s.hi-o.lo))
    def __rsub__(s,o): return Iv(o)-s
    def __mul__(s,o):
        o=o if isinstance(o,Iv) else Iv(o)
        p=np.stack(np.broadcast_arrays(s.lo*o.lo,s.lo*o.hi,s.hi*o.lo,s.hi*o.hi))
        p=np.where(np.isnan(p),0.0,p)   # 0*inf conventions (not used with inf here)
        return Iv(_dn(p.min(0)),_up(p.max(0)))
    __rmul__=__mul__
    def sqr(s):
        lo2,hi2=s.lo*s.lo,s.hi*s.hi
        mx=np.maximum(lo2,hi2); mn=np.where((s.lo<=0)&(s.hi>=0),0.0,np.minimum(lo2,hi2))
        return Iv(_dn(mn) if True else mn,_up(mx)).clip0()
    def clip0(s): return Iv(np.maximum(s.lo,0.0),s.hi)
    def __truediv__(s,o):
        o=o if isinstance(o,Iv) else Iv(o)
        assert np.all(o.lo>0), "division by interval not strictly positive"
        r=Iv(_dn(1.0/o.hi),_up(1.0/o.lo)); return s*r
    def exp(s): return Iv(_dn(np.exp(s.lo),2),_up(np.exp(s.hi),2))
    def log(s):
        assert np.all(s.lo>0); return Iv(_dn(np.log(s.lo),2),_up(np.log(s.hi),2))
    def mid(s): return 0.5*(s.lo+s.hi)
    def rad(s): return 0.5*(s.hi-s.lo)
def volexp(t):
    """exact-range enclosure of phi(t)=e^t-1-t (convex, min 0 at t=0)."""
    f=lambda x: np.expm1(x)-x
    a,b=f(t.lo),f(t.hi)
    hi=_up(np.maximum(a,b),4)
    lo=np.where((t.lo<=0)&(t.hi>=0),0.0,_dn(np.minimum(a,b),4))
    return Iv(np.maximum(lo,0.0),hi)
