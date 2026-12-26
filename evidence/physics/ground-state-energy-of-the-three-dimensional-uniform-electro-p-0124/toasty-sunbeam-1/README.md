# Ground-state energy of the 3D electron gas at r_s = 1: [0.50115, 0.6140] Hartree per electron

The new part is the **upper bound 0.6140** (`run.py` evaluates it as 0.61399). The **lower bound 0.50115 is not ours**: it is the published
bound of jjoshua2 (#352629), which extends Theorem A of detochenko (#350635), and its code is included unchanged.
The width is 0.11285. This is not a solution of the problem, which asks for 1e-4.

## Credit
The upper bound builds on **detochenko (#350635)**: the trial state, notation, Theorem B and Lemmas 1-3 are theirs, and the
functions between the marks BEGIN/END #350635 in `run.py` are their code (Apache-2.0). The third-order remainder,
the eighth-moment inequality and the bound K_8 <= 4H^2 K_6 are from **chelindos-eng (#369666)** and **jjoshua2 (#352629)**.
New here: steps 1, 3 and 4 below, a retuned U and the enclosures of the new integrals. Written with Claude (Claude Opus 5.6);
no human has reviewed the argument.

The lower end (part 1 of `run.py`, between the marks BEGIN/END #352629) is the work of **jjoshua2** and **detochenko**, Apache-2.0.

## Lower bound (published, restated)
Theorem A of #350635 bounds each density wave from below by a commutator with a particle-hole operator and bounds the total price of
these operators by a one-body operator, so that only the filling of one-body levels remains. Its proof is section 2 of #350635. #352629 adds
two refinements; they are proved in the README of its commit 45e87a7 and restated here because later versions only refer to them.
1. *Zero mode.* The proof of (2.6) drops the q = 0 term |Z_0 Psi|^2/V, Z_0 = sum f(g+h) n - sum f h. Since (Z_0-Va)^2 >= 0, this term is at least
   2a<Z_0> - Va^2 for every real a. So lambda gains 2a sum f(g+h), and int C_h is replaced by int C_h + 2a int sum f h + a^2/2.
2. *Splitting of the potential.* The Gaussian splitting is replaced by p(r), the interaction of two copies of a radial charge distribution eta, a
   signed mixture of uniform balls with total charge 1. Its transform 4 pi eta^(q)^2/q^2 is >= 0, and W = 1/r-p is >= 0 and vanishes
   beyond twice the largest radius; W >= 0 is verified in exact rational arithmetic. Dropping W costs p(0)/2 for the self-energy and
   M_2/2 for the background, M_2 = int |x|^2 eta, because int W = (4 pi/3) M_2 and n = 3/(4 pi).
Part 1 uses outward-rounded interval arithmetic and gives 0.5011524.

## Notation
P is the Fermi projection of one spin species, Q = 1-P, R = P-iQ, w = -sum_j U(.-y_j) over the other species, X = w(x)-w(x'),
G = R e^{iw} P e^{-iw} R*, D = G-P, n = 3/(4 pi), nu = n/2, S the structure factor of one species, v(q) = 4 pi/q^2,
s = 1-2 nu S U^. M particles per species, volume V = L^3. K_2j(z) are the moment functions of #350635.
U(r) = sum c_i exp(-r^2/(2 b_i^2)), c = (.0735, .1382, .1045, .0395), b = (.2609, .6317, 1.4067, 3.5753).

    energy <= HF + [E2 + J + E3 + R3]/n + M2 - N(D)^2/(n V)

## Step 1. The exchange term that #350635 drops
Section 3.4 there contains -1/2 E int int phi |D|^2 and discards it. Let phi_a(z) = (1-e^{-z/a})/z, 0 <= phi_a <= 1/a, with transform
v_a(p) = 4 pi/(p^2(1+a^2p^2)) > 0; a = 0.22. For a random kernel A put N(A)^2 = 1/2 E int int phi_a |A|^2. This is a seminorm.
Expand D = A1+A2+A3: A1 = QwP+PwQ, A2 = R[-P X^2/2]R*, A3 = R[P r_3(X)]R*, |r_3| <= |X|^3/6. (The first-order kernel is i[w,P].)
Then N(D) >= N(A1+A2) - N(A3), and N(A1+A2)^2 >= N(A1)^2 - 2|T3| with T3 = Re 1/2 E int int phi_a A1 conj(A2). R is unitary and
phi_a <= 1/a, so N(A3)^2/V <= X6/(72a), X6 = int P^2 (15K2^3+15K2K4+(45/13)K6) (Lemma 1).
With chi_q(k) = 1 if exactly one of k, k+q is in the Fermi ball,
N(A1)^2/V = 1/2 int_q nu S U^^2 Y_a(q), Y_a = int_k int_k' v_a(k-k') chi_q(k) chi_q(k').
*Lower bound of Y_a.* chi_q is the indicator of two lunes A and B, each of volume nu S. Let I_AA and I_AB be the integrals of v_a over
equal and opposite pairs, so Y_a = 2 I_AA + 2 I_AB. With f(k) = n(k)-n(k+q) (+1 on A, -1 on B) and the autocorrelation nu(1-S) of n,
2 I_AA - 2 I_AB = int int v_a f f' = 2 j_a(q), where j_a(q) = int_p v_a(p) nu [S(|p+q|)-S(p)]. So Y_a = 2 j_a + 4 I_AB.
v_a is a convex function of p^2, so Jensen gives I_AB >= (nu S)^2 v_a at the mean squared distance between A and B.
That mean is 2(mu-c^2)+(q/S)^2, where mu is the mean of k^2 over A and c = (q/S-q)/2 its centroid along q
(the mean of k.q+q^2/2 over A is q^2/(2S), by the f-sum rule). The program replaces mu by an upper bound and c by a lower bound.

The second-order density term E3 = nu^2 int int v s U^U^ kbar^2, |third cumulant|/M <= kbar = S1+S2+S3-2max(S1,S2,S3), is as in #350635.

## Step 2 (published). Third-order remainder
R3 = sqrt(phi_2) (sqrt(X6)/6 + sqrt(X8)/24), exactly as in section 1 of #369666, phi_2 = 16 nu^2 int s^2S^2/q^2 dq. X8 = int P^2 times
the eighth-moment bound
105K2^4+525K2^2K4+160K4^2+97K2K6+242 om K6+965 om^2 K4+2K8, om = min(K2, sqrt(K4)/2): proved in #369666 with 251 in place of 160,
and with 160 in #352629. K8 <= 4H^2K6. The program uses om^2 <= K4/4 and om <= (t+K4/t)/4 with t constant on each panel, which keeps the integrand analytic.

## Step 3. T3
The QP and PQ blocks of A2 carry a factor +-i while moments and counts are real, so they drop out of the real part. The
other blocks are -PwQwP and QwPwQ. Hence 2|T3|/V <= int int nu kbar U^(q)U^(q1)U^(q2) min(A b(B), B b(A)), A = 2 nu S(q),
B = 2 nu min(S(q1),S(q2)), where b(A) = (2/(pi a)) arctan(a k_F (A/nu)^(1/3)) is the integral of v_a over the ball of volume A
(rearrangement: v_a is radially decreasing).

## Step 4. M2
(1/2 E<m, phi m>)^(1/2) is a seminorm, so M2 <= (sqrt M22+sqrt M23)^2 for the second- and third-order parts of m.
m2^ is a quadratic statistic sum g rho_q1 rho_q2/V with |g| <= nu kbar U^(q1)U^(q2). Lemma 2 applied to it, with Lemma 3 for the
linear statistic that appears when a point is removed, gives E|m2^(q)|^2/V <= F = nu[4K+5G^2+2G sqrt(4K+4G^2)],
K = int nu S(q2) g^2, G = int |g|, and M22 = (1/2n) int_q v F. M23 is section 3.8 with gamma -> X6/36 and cbar -> 4 cbar
(|r_2(t)| <= 2|t|).

## Large volume
- On the torus the zero-mean Coulomb potential is at least phi_a(z)-C/L (z the nearest image), and phi_a differs by at most C/L
  from the periodic kernel with coefficients v_a(p), p != 0. Since E||D||^2 and E||A_i||^2 are O(V), both replacements cost O(V/L).
- N(A1)^2/V: the averaged |A1(0,z)|^2 converges pointwise and its integral converges, so it converges in L^1 (Scheffe); phi_a is bounded.
- T3, M22 are bounded for finite V by momentum sums with the integrands above. These have Gaussian decay and at worst an
  integrable 1/q singularity (S and kbar are at most 3q/(4k_F)), so the sums converge to the integrals.
- R3, M23 use the finite-volume inequalities of #350635 and #369666 with other polynomials in K2, K4, K6, and the same limit.

## Error analysis of the numerics (upper bound)
- *E2, phi_2, J, N1, E3, T3, M22* are sums over cells with every factor replaced by its extreme value on the cell: S increases,
  U^ and S/q decrease, S <= 3q/(4k_F). This needs no smoothness and the discretisation error has a sign.
  Integrals of q U^ and q U^^2 over cells are closed forms. Tails beyond the grids are below 1e-9.
- j_a is a midpoint sum with error at most range*step*(3/(2k_F)+0.65a)/4, and |j_a'| <= 2 nu covers the cell.
  Proof: j_a'(q) is nu (2/pi) int dp/(1+a^2p^2) times the mean over directions of a derivative of S(|p+q|), which is at most 3/(4k_F) in
  modulus and vanishes unless |p+q| < 2k_F. That restricts p to an interval of length at most 4k_F, so |j_a'| <= 6 nu/pi < 2 nu.
- *R3, M23, X6* use Gauss rules with the Bernstein-ellipse errors of #350635, and its treatment of z > 60.
- Rounding: every sum of positive terms is multiplied by 1+-1e-9 and most get an extra 1e-9 or 1e-10. Sums have fewer than 1e8 terms and
  relative rounding errors below 1e-12. The accuracy of exp, sin, cos and arctan is compared with mpmath at the start. This is
  double precision with explicit allowances, not interval arithmetic.

## Result for the upper bound (Hartree per electron)
| HF | E2 | J | E3 | R3 odd | R3 even | M2 | exchange | total |
|---|---|---|---|---|---|---|---|---|
| 0.646785 | -0.038133 | 0.001952 | 0.001667 | 0.001706 | 0.000365 | 0.000990 | -0.001341 | **0.613993** |

Grids 2, 3 and 4 give 0.614070, 0.613993 and 0.613954; the program uses grid 3.

## Checks made (not part of the proof)
- Sampling: E3 0.001623, T3 0.000542 (all below their bounds), N(A1)^2/n 0.002424 (above its lower bound 0.002164).
- K_2, K_4, K_6 recomputed on three-dimensional grids agree; the difference vanishes with grid spacing and box size.
- The eighth-moment inequality on 24000 random mirror-symmetric projection processes and by adversarial search: worst ratio 0.50.
- A separate AI agent, given only an earlier version of this text and the cited entries, re-derived steps 1, 3 and 4 and found no error; on small
  finite groups with every operator built explicitly all inequalities held, and its own evaluation of each term was on the expected side.
  It suggested using the published R3 (step 2) and pointed out that the bound on j_a' needed a proof; both changes were made afterwards.
  This is not a human review.
- Direct evaluation of the trial state for 14 and 38 electrons agrees with the second-order formula only if step 1 is included.
- Lower bound: a separate floating-point evaluation that shares only the data gives 0.501143, 0.501163 and 0.501167 on successive grids, above
  the certified 0.501152 once converged. r W(r) >= 0, p(0) and M_2 were recomputed from the Fourier transform of eta. The density-wave inequality and
  (2.6) with and without the zero-mode term hold in exact Fock-space tests on rings with 5 and 7 momenta, and with 4 momenta and spin.
