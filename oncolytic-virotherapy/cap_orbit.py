"""Computer-assisted proof of an attracting periodic orbit of the AAS (2020) virotherapy model at N = 1/2000.

Rigorous ingredients (Arb ball arithmetic via python-flint; every quantity is an enclosure):
  * Taylor method of order K for the polynomial vector field and its variational equation,
    with Lagrange remainder bounded by the K-th Taylor coefficient evaluated on an a priori
    enclosure Y of the solution over the step (Y validated by x0 + [0,h] f(Y) subset int Y).
  * Return to the section {U = Us} located by interval Newton on the last step;
    uniqueness of the crossing in that step from U' > 0 on the enclosure.
  * Poincare map P on section coordinates y = (I, E, V).  Mean value form
        P(B) subset P(y0) + DP(B) (B - y0),
    with DP = [Dphi - f (e_U^T Dphi) / f_U] restricted to the y rows/columns.
  * In coordinates z = Q^{-1}(y - y0) (Q a fixed rational matrix), the box B = {|z|_inf <= r}
    is shown to satisfy P(B) subset int B and ||Q^{-1} DP(B) Q||_inf < 1.
    Brouwer/Banach then give a unique fixed point in B, i.e. a periodic orbit, and every
    eigenvalue of DP at it (the nontrivial Floquet multipliers) has modulus < 1, so the orbit
    is orbitally asymptotically stable (locally attracting).
"""
import sys, time
from fractions import Fraction as Fr
from flint import arb, ctx

ctx.prec = 640

def A(q):
    q = Fr(q)
    return arb(q.numerator) / arb(q.denominator)

g, dI, c, dE, al, dV = [A(Fr(s)) for s in ("1", "322581/100000", "135796/10", "112903/100000", "301451/10000", "741935/100000")]
N = A(Fr(1, 2000))
aldI = al * dI
Us_q = Fr(2774, 10000)
Us = A(Us_q)


def field(x):
    U, I, E, V = x
    return [U - U * I - U * U - U * V - U * E,
            U * V - g * I * E - dI * I,
            c * I - dE * E,
            N + aldI * I - dV * V]


def jvec(x, m):
    U, I, E, V = x
    mU, mI, mE, mV = m
    return [(1 - I - 2 * U - V - E) * mU - U * mI - U * mE - U * mV,
            V * mU - (g * E + dI) * mI - g * I * mE + U * mV,
            c * mI - dE * mE,
            aldI * mI - dV * mV]


def conv(a, b, k):
    s = arb(0)
    for j in range(k + 1):
        s += a[j] * b[k - j]
    return s


def taylor(x0, ms, K):
    """Taylor coefficients 0..K of the state (4) and variational columns (list of 4-vectors)."""
    X = [[x0[i]] for i in range(4)]
    M = [[[m[i]] for i in range(4)] for m in ms]
    for k in range(K):
        U, I, E, V = X
        UI, UU, UV, UE, IE = (conv(U, I, k), conv(U, U, k), conv(U, V, k), conv(U, E, k), conv(I, E, k))
        fx = [U[k] - UI - UU - UV - UE,
              UV - g * IE - dI * I[k],
              c * I[k] - dE * E[k],
              (N if k == 0 else arb(0)) + aldI * I[k] - dV * V[k]]
        for i in range(4):
            X[i].append(fx[i] / (k + 1))
        for col in M:
            mU, mI, mE, mV = col
            d0 = (mU[k] - conv(I, mU, k) - 2 * conv(U, mU, k) - conv(V, mU, k) - conv(E, mU, k)
                  - conv(U, mI, k) - conv(U, mE, k) - conv(U, mV, k))
            d1 = conv(V, mU, k) - g * conv(E, mI, k) - dI * mI[k] - g * conv(I, mE, k) + conv(U, mV, k)
            d2 = c * mI[k] - dE * mE[k]
            d3 = aldI * mI[k] - dV * mV[k]
            for i, d in enumerate((d0, d1, d2, d3)):
                col[i].append(d / (k + 1))
    return X, M


def hull(a, b):
    lo = min(a.lower(), b.lower())
    hi = max(a.upper(), b.upper())
    return arb((lo + hi) / 2, (hi - lo) / 2)


def contains_strict(outer, inner):
    return outer.lower() < inner.lower() and inner.upper() < outer.upper()


def apriori(x0, ms, h):
    """Enclosure Y of (x, m) on [t0, t0+h] with x0 + [0,h] F(Y) subset int(Y)."""
    H = arb(0, 1) * h / 2 + h / 2          # the interval [0, h]
    z0 = list(x0) + [v for m in ms for v in m]

    def F(z):
        x = z[:4]
        out = field(x)
        for j in range(len(ms)):
            out += jvec(x, z[4 + 4 * j: 8 + 4 * j])
        return out

    Y = [zi + H * fi for zi, fi in zip(z0, F(z0))]
    for it in range(40):
        Y = [arb(y.mid(), y.rad() * 2 + abs(y.mid()) * arb(2) ** -200 + arb(2) ** -260) for y in Y]
        Yn = [zi + H * fi for zi, fi in zip(z0, F(Y))]
        if all(contains_strict(y, yn) for y, yn in zip(Y, Yn)):
            return Yn
        Y = [hull(y, yn) for y, yn in zip(Y, Yn)]
    return None


def step(x0, ms, h, K):
    """Returns coefficient lists (for point evaluation), remainder coefficients, a priori enclosure."""
    X, M = taylor(x0, ms, K)
    Y = apriori(x0, ms, h)
    if Y is None:
        return None
    Xr, Mr = taylor(Y[:4], [Y[4 + 4 * j: 8 + 4 * j] for j in range(len(ms))], K)
    return X, M, Xr, Mr, Y


def horner(coef, s):
    r = arb(0)
    for a in reversed(coef):
        r = r * s + a
    return r


def evalser(coef, rem, s, K):
    """x(t0+s) for s (arb, inside [0,h]): sum_{k<K} coef_k s^k + rem_K s^K."""
    return horner(coef[:K], s) + rem[K] * s ** K


def choose_h(X, K, tol, hmax):
    # heuristic step from the size of the last coefficients (rigour comes from the remainder)
    best = hmax
    for i in range(4):
        a = abs(X[i][K - 1].mid()) + abs(X[i][K - 2].mid())
        if a > 0:
            h = float((tol / a) ** (1.0 / (K - 1)))
            best = min(best, 0.8 * h)
    return best


def hullset(xh, C, rbox, eps):
    return [xh[i] + sum((C[i][j] * rbox[j] for j in range(len(rbox))), arb(0)) + eps[i] for i in range(4)]


def flow_to_section(xh, C, rbox, ms, T1, K, tol, hmax, hcross, log=False):
    """Lohner-type integration of the set {xh + C r + eps : r in rbox} (plus variational columns ms,
    enclosed for every point of the set) from t=0 to T1, then location of the crossing U = Us.
    Returns enclosures of x at the crossing, variational columns there, crossing-time enclosure.

    One step of length h:  x(h; x) = T(x) + R(x),  T the order-K Taylor polynomial map,
    R(x) in rem_K(Y) h^K for every x in the set (Y a validated a priori enclosure).  Mean value form:
      T(xh + C r + e) - T(xh) in DT(hull) (C r + e),  DT(hull) = enclosure of DT over the hull of the set.
    New set: xh' = mid T(xh), C' = mid(DT C),
      eps' = (T(xh) - xh') + (DT C - C') r + DT eps + R(.)."""
    t = 0.0
    xh = list(xh)
    C = [list(row) for row in C]
    eps = [arb(0)] * 4
    M = [list(m) for m in ms]
    ident = [[arb(int(i == j)) for i in range(4)] for j in range(4)]
    nsteps = 0
    while t < T1 - 1e-15:
        X, _ = taylor(xh, [], K)
        h = min(choose_h(X, K, tol, hmax), T1 - t)
        hull_x = hullset(xh, C, rbox, eps)
        while True:
            hs = arb(h)
            r = step(hull_x, M, hs, K)
            if r is not None:
                break
            h *= 0.5
            if log:
                print(f"      apriori failed, h -> {h:.3e}", flush=True)
            assert h > 1e-8, "step size underflow"
        _, Mc, Xr, Mr, Y = r
        R = [Xr[i][K] * hs ** K for i in range(4)]                  # remainder, valid for all x in set
        Tx = [horner(X[i][:K], hs) for i in range(4)]               # T(xh)
        _, D = taylor(hull_x, ident, K)                              # derivative of Taylor coeffs over hull
        DT = [[horner(D[j][i][:K], hs) for j in range(4)] for i in range(4)]   # DT[i][j]
        DC = [[sum((DT[i][k] * C[k][j] for k in range(4)), arb(0)) for j in range(len(rbox))] for i in range(4)]
        Cn = [[arb(v.mid()) for v in row] for row in DC]
        xn = [arb(v.mid()) for v in Tx]
        eps = [(Tx[i] - xn[i])
               + sum(((DC[i][j] - Cn[i][j]) * rbox[j] for j in range(len(rbox))), arb(0))
               + sum((DT[i][k] * eps[k] for k in range(4)), arb(0))
               + R[i] for i in range(4)]
        xh, C = xn, Cn
        M = [[evalser(Mc[j][i], Mr[j][i], hs, K) for i in range(4)] for j in range(len(M))]
        t += h
        nsteps += 1
        if log and nsteps % 25 == 0:
            print(f"      t={t:.4f} h={h:.4f} rad(eps)={max(float(abs(v).upper()) for v in eps):.2e}", flush=True)
    x = hullset(xh, C, rbox, eps)
    assert x[0].upper() < Us.lower(), "not yet below section at T1"
    hs = arb(hcross)
    r = step(x, M, hs, K)
    assert r is not None, "a priori enclosure failed on crossing step"
    Xc, Mc, Xr, Mr, Y = r
    # all of Y has U' > 0 => U strictly increasing on the step => at most one crossing
    fU_Y = field(Y[:4])[0]
    assert fU_Y.lower() > 0, "U' not positive on crossing step"
    endU = evalser(Xc[0], Xr[0], hs, K)
    assert endU.lower() > Us.upper(), "no crossing within the crossing step"
    # interval Newton for s*: g(s) = U(s) - Us, g' = f_U(x(s)) subset fU_Y
    S = arb(hcross / 2, hcross / 2)
    fY0 = field(Y[:4])
    for it in range(200):
        m = arb(S.mid())
        gm = evalser(Xc[0], Xr[0], m, K) - Us
        # derivative enclosure on the current S: U'(s) = f_U(x(s)), x(S) subset x(m) + f(Y)(S - m)
        xS = [evalser(Xc[i], Xr[i], m, K) + fY0[i] * (S - m) for i in range(4)]
        dS = field(xS)[0]
        if not dS.lower() > 0:
            dS = fU_Y
        Sn = m - gm / dS
        lo, hi = max(Sn.lower(), S.lower()), min(Sn.upper(), S.upper())
        assert lo <= hi, "Newton: empty intersection"
        Snew = arb((lo + hi) / 2, (hi - lo) / 2)
        if Snew.rad() >= S.rad() * 0.999 and it > 5:
            S = Snew
            break
        S = Snew
    # tighten enclosures at crossing: x(S) subset x(m) + f(Y) (S - m)
    m = arb(S.mid())
    fY = field(Y[:4])
    xs = [evalser(Xc[i], Xr[i], m, K) + fY[i] * (S - m) for i in range(4)]
    Ms = []
    for j in range(len(M)):
        dm = jvec(Y[:4], Y[4 + 4 * j: 8 + 4 * j])
        Ms.append([evalser(Mc[j][i], Mr[j][i], m, K) + dm[i] * (S - m) for i in range(4)])
    if log:
        print(f"    steps={nsteps}, crossing s in {S}", flush=True)
    return xs, Ms, arb(T1) + S


def poincare(y, K, tol, hmax, T1, hcross, with_deriv=True, log=False, Q=None, rho=None):
    """Section set {(Us, y + Q z) : |z|_inf <= rho} (a point if Q is None).
    Returns enclosures of P over the set and of DP over the set (3x3)."""
    xh = [Us] + list(y)
    if Q is None:
        C, rbox = [[arb(0)] for _ in range(4)], [arb(0)]
    else:
        C = [[arb(0)] * 3] + [list(row) for row in Q]
        rbox = [arb(0, 1) * rho] * 3
    ms = []
    if with_deriv:
        z = arb(0)
        ms = [[z, arb(1), z, z], [z, z, arb(1), z], [z, z, z, arb(1)]]
    xs, Ms, tau = flow_to_section(xh, C, rbox, ms, T1, K, tol, hmax, hcross, log=log)
    Py = xs[1:]
    DP = None
    if with_deriv:
        f = field(xs)
        DP = [[Ms[j][i] - f[i] * Ms[j][0] / f[0] for j in range(3)] for i in range(1, 4)]
    return Py, DP, tau, xs


# ---------- small exact / interval linear algebra ----------
def fr_inv(Q):
    n = len(Q)
    Mx = [list(map(Fr, row)) + [Fr(int(i == j)) for j in range(n)] for i, row in enumerate(Q)]
    for k in range(n):
        p = next(r for r in range(k, n) if Mx[r][k] != 0)
        Mx[k], Mx[p] = Mx[p], Mx[k]
        pv = Mx[k][k]
        Mx[k] = [v / pv for v in Mx[k]]
        for r in range(n):
            if r != k and Mx[r][k] != 0:
                fct = Mx[r][k]
                Mx[r] = [a - fct * b for a, b in zip(Mx[r], Mx[k])]
    return [row[n:] for row in Mx]


def amat(Qf):
    return [[A(v) for v in row] for row in Qf]


def mm(X, Y):
    return [[sum((X[i][k] * Y[k][j] for k in range(len(Y))), arb(0)) for j in range(len(Y[0]))] for i in range(len(X))]


def mv(X, v):
    return [sum((X[i][k] * v[k] for k in range(len(v))), arb(0)) for i in range(len(X))]


if __name__ == "__main__":
    import numpy as np
    K, tol, hmax = 56, 1e-120, 0.06
    T_guess = 5.637136689980196
    T1, hcross = round(T_guess - 0.03, 6), 0.06
    # starting point from the floating-point orbit (crossing of U = Us)
    y = [arb(v) for v in (1.889e-05, 0.27643, 0.000293670)]
    # --- non-rigorous Newton refinement of the fixed point, using midpoints of the rigorous maps ---
    for it in range(int(sys.argv[1]) if len(sys.argv) > 1 else 6):
        t0 = time.time()
        Py, DP, tau, _ = poincare(y, K, tol, hmax, T1, hcross)
        F = np.array([float((Py[i] - y[i]).mid()) for i in range(3)])
        Jm = np.array([[float(DP[i][j].mid()) for j in range(3)] for i in range(3)]) - np.eye(3)
        # high precision correction using arb midpoints: solve (DP - I) d = -(P(y) - y)
        Fa = [arb((Py[i] - y[i]).mid()) for i in range(3)]
        Ja = [[arb(DP[i][j].mid()) - (1 if i == j else 0) for j in range(3)] for i in range(3)]
        # Cramer in arb
        def det(m):
            return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                    + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
        D = det(Ja)
        d = []
        for col in range(3):
            mcol = [[(-Fa[i] if j == col else Ja[i][j]) for j in range(3)] for i in range(3)]
            d.append(det(mcol) / D)
        y = [arb((y[i] + d[i]).mid()) for i in range(3)]
        print(f"Newton {it}: |P(y)-y| ~ {np.abs(F).max():.3e}, tau ~ {float(tau.mid()):.12f}, eig(DP) ~ {np.linalg.eigvals(Jm + np.eye(3))}, {time.time()-t0:.1f}s", flush=True)
    import pickle
    pickle.dump([v.mid().str(190, radius=False) for v in y], open("fixed_point_y.pkl", "wb"))
    print("y* ~", [v.mid().str(40) for v in y])
