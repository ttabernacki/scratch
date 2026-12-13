"""Rigorous verification step: P(B) subset int(B) and ||Q^{-1} DP(B) Q||_inf < 1 on a box around y*."""
import pickle, time
from fractions import Fraction as Fr
from flint import arb
import numpy as np
from cap_orbit import A, poincare, fr_inv, amat, mm, mv, Us

K, tol, hmax = 56, 1e-120, 0.06
T_guess = 5.637136689980196
T1, hcross = round(T_guess - 0.03, 6), 0.06

ystr = pickle.load(open("fixed_point_y.pkl", "rb"))
# y0: exact rationals near the fixed point (the proof does not need y0 to be the fixed point)
y0q = [Fr(s.strip("[]").split("+/-")[0].strip()).limit_denominator(10 ** 150) for s in ystr]
y0 = [A(q) for q in y0q]

t0 = time.time()
Py0, DP0, tau0, _ = poincare(y0, K, tol, hmax, T1, hcross, with_deriv=True)
print(f"P(y0) computed ({time.time()-t0:.1f}s); |P(y0)-y0| <= {max(abs(Py0[i]-y0[i]).upper() for i in range(3))}")
# Q: rational approximation of the eigenvectors of DP(y0) (any invertible Q is valid)
Dm = np.array([[float(DP0[i][j].mid()) for j in range(3)] for i in range(3)])
w, Vv = np.linalg.eig(Dm)
order = np.argsort(-abs(w))
Vv = np.real(Vv[:, order]); w = np.real(w[order])
Qf = [[Fr(float(Vv[i][j])).limit_denominator(10 ** 12) for j in range(3)] for i in range(3)]
Qi = fr_inv(Qf)
Q, Qinv = amat(Qf), amat(Qi)
print("DP(y0) eigenvalues ~", w)

r = A(Fr(1, 10 ** 50))
box = arb(0, 1) * r                       # [-r, r]
zbox = [box, box, box]
t0 = time.time()
PB, DPB, tauB, xsB = poincare(y0, K, tol, hmax, T1, hcross, with_deriv=True, log=True, Q=Q, rho=r)
print(f"P(B), DP(B) computed ({time.time()-t0:.1f}s); return time in {tauB}")

Lmat = mm(mm(Qinv, DPB), Q)
L = max(sum((abs(Lmat[i][j]) for j in range(3)), arb(0)).upper() for i in range(3))
z0 = mv(Qinv, [Py0[i] - y0[i] for i in range(3)])
zimg = [z0[i] + sum((Lmat[i][j] * zbox[j] for j in range(3)), arb(0)) for i in range(3)]
inside = all(abs(zi).upper() < r.lower() for zi in zimg)
print("||Q^-1 DP(B) Q||_inf <=", L)
print("image of B in z-coords:", [str(zi) for zi in zimg], " r =", r)
print("P(B) subset int B :", inside)
print("contraction       :", L < 1)
print("state on section positive & away from P*:", [str(v) for v in xsB])
assert inside and L < 1
print("VERIFIED: unique fixed point of P in B -> periodic orbit with period in", tauB,
      "; all nontrivial Floquet multipliers have modulus <=", L, "< 1 (locally attracting).")
