# Oncolytic virotherapy (Abernathy–Abernathy–Stevens 2020): steps 1–2

System: U'=U(1-I-U)-UV-UE, I'=UV-γIE-δ_I I, E'=cI-δ_E E, V'=N+αδ_I I-δ_V V,
Kim et al. parameters taken as exact rationals.

## Step 1 — N0 is the unique Hopf point (exact; step1.py, step1b.py)
- Equilibria of the U,I,E equations lie on a conic in (I,V) not involving N; t=V/I parametrizes it:
  I=(t-δ_I)/(t²+κt+γβ), V=tI, E=βI, U=1-I-E-V, N=δ_V V-αδ_I I, with β=c/δ_E, κ=1+β.
- N(t) is strictly increasing from 0 (t=αδ_I/δ_V) to δ_V (t→∞), and U,I,V>0 throughout,
  so there is exactly one positive equilibrium P* for each N in (0,δ_V).
- a3,a2,a1,a0 > 0 on the whole branch (no roots of their numerators/denominators; Sturm).
- Δ=a3a2a1-a1²-a3²a0 has numerator of degree 8 in t with exactly ONE root on the branch,
  simple (squarefree), Δ<0 below it and Δ>0 above it.
- Hence: P* is locally asymptotically stable for all N0<N<δ_V, unstable (2 eigenvalues in Re>0)
  for 0<N<N0, with a single transversal crossing (Liu's criterion) at
  N0 ∈ [8.191946111432813904114425e-4, 8.191946111432813904114429e-4].

## Step 2 — the Hopf bifurcation is supercritical (interval arithmetic; step2.py)
- Arb ball arithmetic (300 bits) on the enclosure of t0: ω = 1.18878304467736686013725(±8e-24).
- The system is quadratic, so l1 = (1/2ω) Re[-2<p,B(q,A⁻¹B(q,q̄))> + <p,B(q̄,(2iω-A)⁻¹B(q,q))>].
- Certified l1 < 0 (sign is independent of eigenvector scaling). With |q|=1, l1 ≈ -0.3975 (check2.py).
- Independent checks: B matches the vector field to 4e-17; simulations give limit-cycle amplitude
  ∝ sqrt(N0-N) (U amplitude/sqrt(N0-N) ≈ 6.56–6.62 for N0-N = 2e-6…3.2e-5) and decay just above N0.

## Consequence
A stable periodic orbit is born at N0 and exists for N slightly below N0 (local version of
conjecture (b)); P* is locally stable on all of (N0,δ_V) (local version of (a)). The global
statements (attraction of every solution) remain open: steps 3–4.

## Step 3 — computer-assisted proof of an attracting periodic orbit at N = 1/2000 (cap_orbit.py, cap_verify.py)
- Section Σ = {U = 2774/10000}, coordinates y = (I, E, V); return map P near period T ≈ 5.637.
- Rigorous integrator: Arb ball arithmetic (640 bits), Taylor order 56, Lagrange remainder from a
  validated a priori enclosure, Lohner-type affine set propagation (x̂ + C r + ε) to defeat the
  wrapping effect (naive intervals inflate by ~e^{12.6 t} ≈ 1e31 per period), interval Newton for the
  crossing time with uniqueness from U' > 0 on the crossing step.
- Box B = y0 + Q[-r,r]^3, r = 1e-50, Q ≈ eigenvectors of DP (fixed rational matrix), y0 rational.
- Certified: |P(y0) - y0| ≤ 9.2e-79; image of B in z-coords ⊂ [±6.3e-51] × [±7.5e-55] × [±9.9e-68]
  (strictly inside B); ||Q⁻¹ DP(B) Q||_∞ ≤ 0.625091984… < 1.
- Conclusion (theorem, computer-assisted): at N = 1/2000 the system has a periodic orbit with period
  T ∈ 5.63713668987906578659769258255646525467252706369 ± 5e-50, passing through
  (U,I,E,V) ≈ (0.2774, 1.8891e-5, 0.27643, 2.9366e-4); it is the unique fixed point of P in B and all
  nontrivial Floquet multipliers have modulus ≤ 0.6251 < 1, so it is orbitally asymptotically stable.
- Numerical (not certified) multipliers: 0.62509, 7.48e-5, ≈0.
- Not proved: that this orbit attracts EVERY solution not on the stable manifold of P* (global part of (b)).
- Reproduce: python3 cap_orbit.py 7 (≈5 min, refines y*), then python3 cap_verify.py (≈1.5 min).
  Logs: newton.log, verify.log. Requires python-flint 0.9, numpy.
