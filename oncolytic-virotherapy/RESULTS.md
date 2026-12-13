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

## Step 4 — global convergence for part (a): progress at N = 1 (work in progress)
Strategy: (A) certify a large explicit basin K = {W ≤ L} of P*; (C) show every solution enters K.

### Numerical evidence
- All 120 random initial data from the absorbing region (N = 1 and 0.01) converge, in log coordinates
  with a stiff solver (probe_log.py). Slow cases (t up to ~7000) start with E0 in the thousands:
  U is crushed to ~e^{-E0/δ_E}, then recovers at rate ≈ 1 − N/δ_V.
- Li–Muldowney (constant metric) is ruled out: λ1+λ2 of J reaches ≈ +45 near U≈1, V≈13 (lm_probe.py).

### (A) Certified basin at N = 1 — DONE (computer-assisted, interval arithmetic)
- W = Σ w_k φ_k, 21 features: Volterra terms in U, I, V and products of
  {ln(U/U*), ln(I/I*), E/E*−1, V/V*−1, U/U*−1, I/I*−1} (degree 2), weights from an LP
  (lp_lyap.py, lp_level.py; coercivity constraints; cutting planes). Weights: cert_W_N1.npy
  (floats, used as exact rationals).
- verify_basin.py + verify2.py: P* enclosed in Arb from the exact parametrization; vectorised interval
  branch-and-bound in (ln U, ln I, E, V) with mean-value forms (sympy → interval code, ival.py, symival.py).
  * Local ball: with M solving A_sᵀM + MA_s = −I (rationalised), rigorous eigenvalue bounds give
    dV2 < 0 on {hᵀMh ≤ 1.23e-4}, h = x/P* − 1 (explicit quadratic remainder bound).
  * Search box ln U, ln I ∈ [−200, 0], E ∈ [0, 20], V ∈ [N/δ_V, 1.5]: W > 7 verified on all
    non-invariant faces (E = 0 and V = N/δ_V are inflow faces).
  * dW < 0 on {W ≤ 7} minus the ball: ~1.26M boxes, 0 unresolved (verify_N1_L7.log), ≈1 min.
- Conclusion: every solution entering K = {W ≤ 7} ∩ box converges to P* (N = 1).
- Rounding: numpy IEEE ops widened 1 ulp outward; exp/log/expm1 widened 2–4 ulp (assumes libm
  error < 1 ulp). A full Arb re-check of the box list would remove that assumption.
- At L = 10 the same W has genuine counterexamples (dW > 0 at W ≥ 7.78), so L = 7 is near this W's limit.

### (C) Entry into K — OPEN
- Rigorous absorbing set D2 (lemmas checked by hand): U+I ≤ 1+ε, N/δ_V−ε ≤ V ≤ (N+αδ_I(1+ε))/δ_V+ε,
  0 ≤ E ≤ c(1+ε)/δ_E+ε, and I ≥ κU with κ = V_min/(2(δ_I+1)) (uses γ = 1:
  d ln(I/U)/dt = UV/I − δ_I − 1 + U + I + V). In coordinates (I, ρ = U/I, E, V), D2 is a compact box.
- Searching for an entry function W2 with dW2 ≤ −η on D2 \ K (lp_entry.py, verify_entry.py):
  * Log-product features fail in the deep U→0 tail (wrong sign ∝ ln U · E'), so only ln U, ln I linear
    plus polynomial/log(1+E)/ln V features are used; then dW2 is a polynomial in (I, ρ, E, V).
  * LP fits reach 0–40 violations per 1.6M held-out samples but never converge to 0. Failures lie in
    scattered transient corners (U ≈ 0 with I ≈ 1; I/U at its lower bound; E in the hundreds).
    The interval verifier did not close.
- Next idea: split D2 — analytic near-face lemma for F = {U+I ≤ ε} (there E+(c/δ_I)I and V
  relax, then u' ≥ a/2 > 0), W2 or rigorous Taylor flow on the compact remainder.

### Still needed for the full conjecture (a)
(C) at fixed N; then N-intervals (P* and W depend on N; same B&B with N as an interval), and the
two degenerate ends: N ↓ N0 (Hopf, needs a normal-form/centre-manifold argument) and N ↑ δ_V
(transcritical, P* → P0).
