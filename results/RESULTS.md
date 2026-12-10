# Results: Correlated Risk in Agentic Liability

Paper: **Correlated Risk in Agentic Liability**, Shuo Li Liu, November 2026 (arXiv:2612.13783, https://arxiv.org/abs/2612.13783).

All experiments use fully synthetic economies defined in the paper (no market data). Every number below is taken from the files written by the final run of `python -m exp.<name>` (full configuration, about 50 s in total). `M*lambda` is set to 1 except in Experiment "Common-failure contamination" (`M*lambda = 10`, Figure 1) and "Linear private-production" (`M=100, lambda=.6`, Appendix G). Boolean property checks are in `results/exp<N>_checks.csv`; paper-versus-replication tables in `results/exp<N>_comparison.csv`.

## Summary of verdicts

| Experiment | Compared metrics | Verdict |
|---|---|---|
| Baseline robust ES pricing (two-state, three-state) | 12 values (.6, .216, .008/.99/.002, .384, O_E=.02, .75/.75/.6/.6, gain 0) | all reproduced (exact) |
| Inverse-logarithmic procurement ceiling (Prop. 2) | 6 values; limit Omega log(1/tau) -> J_*(Vbar-F) | reproduced; one 5% tolerance check partially reproduced (see below) |
| Optimal testing depth (Prop. 8) | 15 property checks | all hold |
| Common-failure contamination (Prop. 4, Figure 1) | 28 values | 25 reproduced; Panel B at chi=.75 (3 values) not reproduced |
| Shared interpretation error (Prop. 3) | 13 property checks | all hold |
| Linear private-production bound (Prop. 5, App. D) | 23 values, 24 property checks | all reproduced / hold |

## Baseline robust ES pricing and the value of state-excluding evidence (two-state Bernoulli and three-state examples)

Section 2 and Section 3.1 (Proposition 1). Files: `exp1_comparison.csv`, `exp1_metrics.json`, `exp1_proposition1.csv`, `exp1_saving_vs_tau.csv`, `exp1_checks.csv`.

- Two-state economy (p=.2, tau=.1): static charge R_tau^0 = .6 at a=(.5,.5) (LP and grid search agree); diagnostic-routed payout probabilities .008/.99/.002 at 0/.2/1, ES .216, mean .2, saving .384*M*lambda; the optimal contingent charge R_tau^E also equals .216. E[a(S)X | S=s] = p for every record and state (max deviation 2.8e-17). Overlap O_E = .02. All **reproduced** (exact).
- Exact discrete ES equals the Rockafellar-Uryasev infimum (equation (1)) to 2.2e-16 over 200 random laws.
- Proposition 1 bounds hold at all 8 evaluated tau <= O_E; V_E(tau) falls to 0 as tau -> 0; limiting gain equals 0 (r_inf({1,2}) = .6 for both records).
- Three-state example (p=1/2): r_inf(Theta) = .75; endpoint of the record that excludes state 3 (states {1,2}) = .75; endpoints {1,3} and {2,3} = .6; limiting gain = 0. R_tau^E = R_tau^0 = .75 at every tau down to 1e-5. All **reproduced**.

## Inverse-logarithmic procurement ceiling for enforceable evidence (Proposition 2)

Section 3.2, Appendices A.4-A.5. Files: `exp2_comparison.csv`, `exp2_limit.csv`, `exp2_overlap_bounds.csv`, `exp2_perfect_information_bound.csv`, `exp2_exclusion.csv`, `exp2_heterogeneous.csv`, `exp2_ceiling.png`, `exp2_checks.csv`.

Economy p=.2: r_inf = .6, r_inf^PI = .2, Delta = Vbar = .4 (M*lambda = 1) — **reproduced**. Source: symmetric binary, eps=.2, unit cost, J_* = 0.22314. Setup costs F in {.05,.1,.2}.

| F | J_*(Vbar-F) | Omega*log(1/tau) at tau=1e-6 | ratio |
|---|---|---|---|
| .05 | 0.07810 | 0.07718 | 0.988 |
| .1 | 0.06694 | 0.06547 | 0.978 |
| .2 | 0.04463 | 0.04239 | 0.950 |

- The convergence from below holds; ratios at tau=1e-150 are .9949 (F=.05), .9944 (F=.1), .9933 (F=.2); k*/log(1/tau) -> 1/J_* (1.002-1.003 at 1e-150); V_{d*} -> Vbar (.997-.998 at 1e-6 grid end); k* is nondecreasing as tau falls.
- Verdict: Omega*log(1/tau) limit **reproduced** (within 10% at tau=1e-6 for all F, converging to 0.7%). The stricter 5% tolerance at tau=1e-6 holds for F=.05 and F=.1 and narrowly fails for F=.2 (ratio .9497, i.e. 5.03% below); the limit itself is approached at smaller tau (the convergence is logarithmically slow).
- Closed form V_d = M*lambda[(1-p)/2 - alpha_k p(1-p)/tau]_+ matches to 1.1e-16 over 291 designs; overlap bounds (30) hold for all 13 designs; H_tau bounds every design saving and equals Vbar for tau <= p; designs costing below 0.9, 0.75, 0.5 of log(1/tau)/J_* have zero saving; the Delta=0 economy funds no design.
- With a single-type library the information per cost equals J_* for every design; a heterogeneous menu (counts [59,0,0]) gives information per cost 0.2231, equal to J_* to four digits.

## Optimal testing depth with source-level labeling errors (Proposition 8)

Section 3.3, Appendix A.6. Files: `exp3_limit.csv`, `exp3_depth_search.csv`, `exp3_fixed_source_overlap.csv`, `exp3_zero_error_funding.csv`, `exp3_zero_error_variance.csv`, `exp3_information_depth.png`, `exp3_checks.csv`.

Grid eta in {.05,.1,.2,.3,.4}, eps in {.01,.05,.1,.2,.3,.4}, depth 1..300 (limit checked to n=6000), z in {.1,.5,1,2,5,10}. All 15 checks hold:
- J_n is nondecreasing for all 30 (eta,eps) pairs and converges to I_eta (largest gap at n=6000: 6.1e-12); J_n equals the information of the ordered record (n<=10); majority-of-U information never exceeds J_n.
- Likelihood ratio of the mixture laws lies within [eta/(1-eta), (1-eta)/eta].
- Preference between depth pairs follows z(J2-J1) >= J1 n2 - J2 n1 with a single switch (173 pairs; 7 pairs with J2=J1 to machine precision skipped); smallest and largest maximizing depths are nondecreasing in z; maximizer sets are finite and interior at tabulated z.
- eta=0: J_n = n I_eps (max error 5.1e-13); depth*I_eps/log(1/tau) = 1.0034 at tau=1e-48.
- Every K-source record has overlap >= O_K (80 random records); savings vanish for tau <= p*O_K (240 cases).

## Common-failure contamination and the funding threshold (Proposition 4, Figure 1, Appendices B and C)

Section 4.2, Appendices B-C. Files: `exp4_comparison.csv`, `exp4_metrics.json`, `exp4_panel_a.csv`, `exp4_panel_b.csv`, `exp4_panel_b_savings_by_reports.csv`, `exp4_panel_b_chi_sensitivity.csv`, `exp4_figure1.png`, `exp4_checks.csv`.

- Appendix C economy: support coordinates in [0,1] with mean p=.3; static endpoint .582 at (.34,.28,.38); the combination with weights (.24,.46,.30) equals (.582,.582,.582); state-known endpoints .45; Delta = .132 — **reproduced** (exact).
- Identity (31) holds to 3.3e-16; the charge is nondecreasing in delta; identities (13)-(14) (direct contaminated program = chi + k * uncontaminated program at tau_hat) agree to 2.2e-15 over 24 programs; for chi_tau >= 1 every charge is one and savings are zero.
- Panel A: net budgets 1.02, .69, .36, .03, -.30 at chi = 0, .25, .5, .75, 1 and chi_F = 17/22 = .77273 — **reproduced** (exact).
- Panel B (reports flip the state w.p. .2, unit cost, m in {1,3,5,9,15}):

| chi | tau=.08 paper / here | tau=.05 paper / here | tau=.025 paper / here | verdict |
|---|---|---|---|---|
| 0 | .290 / .286 | .135 / .132 | .087 / .0864 | reproduced |
| .25 | .105 / .105 | .068 / .0687 | .050 / .0489 | reproduced |
| .5 | .033 / .033 | .028 / .0277 | .021 / .0208 | reproduced |
| .75 | .005 / .0012 | .004 / .0006 | .003 / .0000 | **not reproduced** |
| 1 | 0 / 0 | 0 / 0 | 0 / 0 | reproduced |

  Individual cells at chi=0 and .25 deviate by up to 4e-3 in absolute value (largest relative gap 2.2% at chi=0, tau=.05; 2.4% at chi=.25, tau=.025), within the verdict threshold.
- The chi=.75 row is not reproduced; its cause was not identified. What was checked: (i) the same code reproduces chi=0, .25, .5 and chi_F; (ii) identities (13)-(14) hold to 2e-15, so the contaminated LP is consistent with the uncontaminated one at tau_hat = .025 for tau = .08; (iii) the paper's values at chi=.75 would require a saving V_m = F + m*ceiling, i.e. at least .305 for m=1, .315 for m=3, .325 for m=5, .345 for m=9 and .375 for m=15 against the perfect-information saving bound (1-chi)*1.32 = .33 (Panel A) that applies to every m; for m=1,3,5 these savings are close to the perfect-information bound, which reports with error .2 cannot attain (our V_1, V_3, V_5 at tau=.08 are 0, .041, .158); (iv) a sensitivity run over chi in {.6,.65,.7,.72,.75} (`exp4_panel_b_chi_sensitivity.csv`) gives ceilings .0056/.0050/.0032 at chi=.70, close to the paper's chi=.75 row; the ceiling is steep in chi near .75 because the perfect-information net budget is only .03 there.

## Shared interpretation error: uniform loss of evidence value (Proposition 3)

Section 4.1. Files: `exp5_overlap_identity.csv`, `exp5_lp_robust_saving.csv`, `exp5_uniform_bound.csv`, `exp5_bound.csv`, `exp5_shared_error.png`, `exp5_checks.csv`. Economy p=.2; gamma_bar in {.05,.1,.2,.4}; tau down to 1e-6; sources of error .2.

All 13 checks hold: overlap identity O(P^g,Q^g) = 2g + (1-2g)O(P,Q) to 5.6e-16 for random asymmetric product laws; robust saving lies in [0, boundary-experiment saving at gamma_bar]; the worst case over gamma is attained at gamma_bar (160 cases); robust saving <= M*lambda(R_tau^0 - R_{tau/(2 gamma_bar)}^0) at all 115 cases with tau <= 2 gamma_bar (max excess 5.6e-16); the supremum over designs (counts and depths, ML routing) vanishes at tau <= 1e-3; the saving falls below a setup cost F=.05 at small enough tau for every gamma_bar; with any gamma_bar > 0 the limiting gain is 0 whereas the uncontaminated perfect diagnostic has gain .4.

## Linear private-production funding bound and its sharpness (Proposition 5, Appendix D)

Section 5, Section 7, Appendices D and G. Files: `exp6_comparison.csv`, `exp6_finite_comparison.csv`, `exp6_metrics.json`, `exp6_overlap_alpha.csv`, `exp6_liability_programs.csv`, `exp6_d3_construction.csv`, `exp6_enforceable_repetition.csv`, `exp6_private_production.png`, `exp6_checks.csv`.

- Reversed-loadings economy (p=.1, ell=.2, h=.8, M=100, lambda=.6, F=1): R_tau^0 = .55, P_tau^0 = 37, Vbar = 16.2, B_tau = 26 — **reproduced** (exact).
- Appendix G finite comparison (feasible enforceable price and private-production upper bound): at tau = .05, .025, .01, .005, .001 the feasible procurement values (5.470, 4.022, 3.059, 2.611, 1.971) and hidden bounds (8.710, 3.733, 1.375, .670, .131) match the paper to within 5e-4 — **reproduced**; separation (enforceable price above private bound) holds from tau=.025 on and not at tau=.05, as in the paper; envelope values at tau=.01 and .025 also reproduced.
- Condition (17) holds with H=kappa for binary exponential-accuracy panels (max ratio 1.0000) and with H = 2 max|h_s| for exponential-family records (.991); alpha_E <= min{O, 1/2} and alpha_E = O/2 under reflection.
- Audit: 100 random nonnegative menus x 300 deteriorations (max ratio to bound (19) .613), 36 complete-liability LPs (32 funded; max ratio .963; 4 unfunded) all satisfy (18) and (19); omega is below the reflected ceiling H_g B_tau tau/(2p-tau) (max ratio .317).
- D.3 construction: omega/tau = 22.284 = kappa A^2/(16 p V_*(1-lambda)) at every tau; first-order condition omega = kappa eps (1-p) b; truthful reporting beats constant and inverted reporting; participation holds; b = 10.556 <= M*ell; gross saving V_* - A/2; premium increase below A/4; funding slack >= 3.81; no finite panel with the same total effort is more accurate.
- Enforceable repetition design: scaled price approaches (J/c)(Vbar-F)/(1+eta) from below; optimized Omega^obs*log(1/tau) = 3.380 vs (J/c)(Vbar-F) = 3.392 at the smallest tau; Omega^hid/Omega^obs falls with tau and ratio/(tau log(1/tau)) = 38.66 vs the limit 38.52.

## Deviations from the paper

- **Parameters not specified in the paper** (chosen by the replication): for the baseline and Propositions 2, 3, 8 the paper gives no M, lambda (set to M*lambda=1), no source-error/cost grids (eps=.2 unit cost for Proposition 2 and 3; the grids in Experiment "Optimal testing depth" above), no F grid for Proposition 2 (F in {.05,.1,.2}) and no gamma_bar/tau grids for Proposition 3. The loss-law sets in the two baseline examples are taken to be singletons per state.
- **Routing in the baseline example**: "routes to the architecture it identifies as constant" is implemented as full weight on the architecture whose payout is constant p in the reported state.
- **Proposition 8, eta=0 boundary**: one might expect information per cost to be strictly decreasing in depth. With J_n = n I_eps the rate n I_eps/(c0 + c1 n) is strictly increasing in n (toward I_eps/c1), so deeper single sources dominate splitting and there is no finite maximizer; the implementation checks that statement. The tilted-log-likelihood variance is checked as at most n[log((1-eps)/eps)]^2 (ratio up to 1.0000); equality is not claimed.
- **Proposition 2, 5% tolerance at tau = 1e-6** for F=.2 narrowly fails (ratio .9497), see above; convergence is logarithmically slow.
- **Figure 1 Panel B, chi=.75**: three values differ from the paper (above); cause not identified.
- **Proposition 3 robust saving**: defined as the optimized contingent charge against the worst contaminated law family, following the structure of the paper's proof; the paper gives no separate numerical specification.
- No market data, no universe and no sample period are involved; no instrument was excluded.

## Not reproduced

- Figure 1 Panel B values at chi = .75 (tau = .08, .05, .025); see above.
- The paper's CARA participation frontier (Figure 2), the Figure 3 fee comparison and Figure 4 (Sections 6-7, Appendices G-H) concern CARA participation and a delivery-fee comparison that this replication does not implement; only the Appendix G private-production bound table is reproduced.
