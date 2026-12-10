"""Experiment parameters. Each variable states its meaning, unit and source."""

import numpy as np

SEED = 20261210  # random seed for audits and random instances; not specified in the paper

# ---- Experiment 1: baseline robust ES pricing (Section 2, Section 3.1, Proposition 1) ----
EXP1_P = 0.2  # mean unit payout p of the two-state Bernoulli economy (Section 2)
EXP1_TAU = 0.1  # assessed tail mass tau (Section 2)
EXP1_DIAGNOSTIC_ERROR = 0.01  # statewise error of the binary diagnostic (Section 2)
EXP1_M_LAMBDA = 1.0  # product of book size M and ES weight lambda; not specified in the paper (savings scale linearly)
EXP1_TAU_GRID = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 1e-4, 1e-5, 1e-6]  # tail masses for the limit check; not specified
EXP1_THREE_STATE_TAU_GRID = [0.1, 0.05, 0.01, 1e-3, 1e-4, 1e-5, 1e-6]  # tail masses for the three-state limit check; not specified
EXP1_REFERENCE = {  # values stated in Section 2 and Section 3.1
    "static_charge": 0.6,
    "routed_es": 0.216,
    "routed_probs": (0.008, 0.99, 0.002),  # payout probabilities at 0, .2, 1
    "saving": 0.384,
    "overlap": 0.02,
    "three_state_static": 0.75,
    "three_state_records": (0.75, 0.6, 0.6),
}

# ---- Experiment 2: inverse-logarithmic procurement ceiling (Section 3.2, Proposition 2, Appendix A.4-A.5) ----
EXP2_P = 0.2  # mean unit payout of the Bernoulli economy (Section 2)
EXP2_M_LAMBDA = 1.0  # M*lambda; not specified in the paper
EXP2_SOURCE_ERROR = 0.2  # error of the symmetric binary source type; not specified for this proposition
EXP2_SOURCE_COST = 1.0  # cost units of one source; not specified for this proposition
EXP2_SETUP_COSTS = [0.05, 0.1, 0.2]  # setup cost F in (0, Vbar); not specified in the paper
EXP2_TAU_GRID = [10.0 ** (-j) for j in range(1, 7)]  # tail masses 1e-1 ... 1e-6
EXP2_TAU_GRID_EXTENDED = [1e-10, 1e-20, 1e-40, 1e-80, 1e-150]  # extra tail masses to display the limit; not specified
EXP2_K_FACTOR = 1.5  # largest design size is K_FACTOR*log(1/tau)/J repetitions, not specified in the paper
EXP2_K_MIN_POINTS = 60  # lower bound on the largest design size at moderate tau; not specified in the paper
EXP2_HETEROGENEOUS_TYPES = [(0.2, 1.0), (0.1, 3.0), (0.3, 1.0)]  # (error, cost) menu for heterogeneous check; not specified
EXP2_HETERO_TAU = 1e-6  # tail mass for the heterogeneous design search; not specified
EXP2_LP_TAU = [0.1, 0.05, 0.02]  # tail masses at which ML-routing savings are compared with the LP optimum; not specified
EXP2_LP_K = [1, 2, 3, 4, 5, 6]  # design sizes for the LP comparison; not specified
EXP2_RELATIVE_TOLERANCE = 0.05  # target relative error of the limit at tau=1e-6; stated in the experiment plan, not in the paper

# ---- Experiment 3: testing depth with source-level labeling error (Section 3.3, Appendix A.6, Proposition 8) ----
EXP3_ETA_GRID = [0.05, 0.1, 0.2, 0.3, 0.4]  # shared labeling error eta in (0,1/2); not specified in the paper
EXP3_EPS_GRID = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4]  # per-observation error eps in (0,1/2); not specified in the paper
EXP3_N_MAX = 300  # largest depth in the depth grid; not specified in the paper
EXP3_N_MAX_LIMIT = 6000  # largest depth used for the convergence-to-I_eta check; not specified in the paper
EXP3_FEE_RATIOS = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]  # z = c0/c1; not specified in the paper
EXP3_FEE_RATIO_FINE = np.geomspace(0.01, 200.0, 400)  # fine z grid for monotone-maximizer check; not specified
EXP3_C1 = 1.0  # per-observation cost c1; not specified in the paper
EXP3_K_SOURCES = [1, 2, 3, 4]  # fixed bounds K on the number of sources; not specified in the paper
EXP3_DEPTH_SAMPLES = 40  # random depth vectors per K in the overlap check; not specified
EXP3_DEPTH_MAX = 14  # largest per-source depth in the enumerated overlap check; not specified
EXP3_ETA_ZERO_EPS = 0.2  # eps for the eta=0 boundary and the depth/log(1/tau) check; not specified
EXP3_FUNDING_P = 0.2  # Bernoulli economy mean for the optional funding embedding (Section 2)
EXP3_FUNDING_F = 0.1  # setup cost for the funding embedding; not specified
EXP3_FUNDING_TAU = [1e-3, 1e-6, 1e-12, 1e-24, 1e-48]  # tail masses for the funding embedding; not specified
EXP3_FUNDING_C0 = 1.0  # source fee c0 in the funding embedding; not specified

# ---- Experiment 4: common-failure contamination (Section 4.2, Proposition 4, Figure 1, Appendices B, C) ----
EXP4_P = 0.3  # mean unit payout (Appendix C)
EXP4_M_LAMBDA = 10.0  # M*lambda (Figure 1 caption)
EXP4_SETUP_COST = 0.3  # setup cost F (Figure 1 caption)
EXP4_FLIP = 0.2  # report error probability (Appendix C, Figure 1 caption)
EXP4_REPORT_COUNTS = [1, 3, 5, 9, 15]  # numbers of independent binary reports (Figure 1 caption)
EXP4_TAU_GRID = [0.08, 0.05, 0.025]  # tail masses (Figure 1)
EXP4_CHI_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]  # common full-loss shares of the assessed tail (Figure 1)
EXP4_CHI_SENSITIVITY = [0.6, 0.65, 0.7, 0.72, 0.75]  # shares around the paper's chi=.75 column for a sensitivity table; implementation choice
EXP4_PANEL_A_PAPER = [1.02, 0.69, 0.36, 0.03, -0.30]  # Panel A net budget values (Figure 1)
EXP4_PANEL_B_PAPER = {  # Panel B ceilings, rows chi, columns tau = .08, .05, .025 (Figure 1)
    0.0: [0.29, 0.135, 0.087],
    0.25: [0.105, 0.068, 0.05],
    0.5: [0.033, 0.028, 0.021],
    0.75: [0.005, 0.004, 0.003],
    1.0: [0.0, 0.0, 0.0],
}
EXP4_STATIC_ENDPOINT = 0.582  # static endpoint (Appendix C)
EXP4_STATE_KNOWN_ENDPOINT = 0.45  # state-known endpoint (Appendix C)
EXP4_DELTA_PAPER = 0.132  # Delta = static minus state-known endpoint (Appendix C)
EXP4_STATIC_PORTFOLIO = (0.34, 0.28, 0.38)  # static portfolio attaining .582 (Appendix C)
EXP4_LOWER_BOUND_WEIGHTS = (0.24, 0.46, 0.30)  # convex weights proving the lower bound (Appendix C)
EXP4_IDENTITY_TOLERANCE = 1e-7  # numerical tolerance for identities (13), (14), (31); implementation choice
EXP4_BRUTE_FORCE_STEP = 0.05  # simplex grid step for the brute-force static check; implementation choice

# ---- Experiment 5: shared interpretation error (Section 4.1, Proposition 3) ----
EXP5_P = 0.2  # mean unit payout of the Bernoulli economy (Section 2)
EXP5_GAMMA_BAR = [0.05, 0.1, 0.2, 0.4]  # contamination caps gamma_bar < 1/2; not specified in the paper
EXP5_SOURCE_ERROR = 0.2  # binary test error; not specified for this proposition
EXP5_K_LP = [1, 2, 3, 5, 8]  # numbers of tests for the LP-optimized robust saving; not specified
EXP5_K_GRID = [1, 2, 3, 5, 8, 12, 20, 40, 80, 160]  # numbers of tests for the uniformity check; not specified
EXP5_TAU_GRID = [0.8, 0.5, 0.3, 0.2, 0.1, 0.05, 0.01, 1e-3, 1e-4, 1e-6]  # tail masses (grid down to 1e-6); partly not specified
EXP5_GAMMA_GRID_POINTS = 5  # gamma values in [0, gamma_bar] used to locate the worst case; implementation choice
EXP5_DEPTHS = [1, 3, 10, 30]  # depths of the shared-error source in the depth family; not specified
EXP5_DEPTH_ETA = 0.1  # shared labeling error of the depth family; not specified
EXP5_SETUP_COST = 0.05  # positive setup cost F for the coverage check; not specified
EXP5_N_RANDOM_RECORDS = 30  # asymmetric random record pairs for the overlap identity; not specified

# ---- Experiment 6: private production (Section 5, Proposition 5, Appendix D, Appendix G calibration) ----
EXP6_P = 0.1  # mean unit payout (Appendix G calibration)
EXP6_ELL = 0.2  # low loading (Appendix G calibration)
EXP6_H = 0.8  # high loading (Appendix G calibration)
EXP6_M = 100.0  # book size (Appendix G calibration)
EXP6_LAMBDA = 0.6  # ES weight (Appendix G calibration)
EXP6_F = 1.0  # setup cost (Appendix G calibration)
EXP6_KAPPA = 1.0  # accuracy decay: error (1/2) exp(-kappa e) (Appendix G calibration)
EXP6_STATIC_CHARGE = 0.55  # R_tau^0 for tau <= p (Appendix G)
EXP6_STATIC_PRICE = 37.0  # P_tau^0 (Appendix G)
EXP6_VBAR = 16.2  # perfect-information saving bound (Appendix G)
EXP6_B_TAU = 26.0  # compensation budget B_tau (Appendix G)
EXP6_TAU_GRID = [0.09, 0.05, 0.02, 0.01, 0.005, 0.001]  # tail masses below p; not specified
EXP6_PANEL_SIZES = [1, 2, 3, 4, 5]  # numbers of exponential-accuracy tests in condition-(17) panels; not specified
EXP6_EFFORT_SAMPLES = 200  # random effort vectors for the condition-(17) check; not specified
EXP6_AUDIT_MENUS = 100  # random nonnegative payment menus (Appendix D.4)
EXP6_AUDIT_DETERIORATIONS = 300  # local deteriorations (Appendix D.4)
EXP6_AUDIT_LPS = 36  # complete-liability linear programs (Appendix D.4)
EXP6_AUDIT_TAU = [0.05, 0.02, 0.01]  # tail masses used in the audit; not specified
EXP6_AUDIT_RECORDS = 3  # records per audit instance; not specified
EXP6_D3_A_GRID = [0.09, 0.05, 0.02, 0.01, 0.005, 0.001]  # tail masses for the D.3 construction (tau < p)
EXP6_ENFORCEABLE_ERROR = 0.2  # symmetric source error for the enforceable comparison; not specified
EXP6_ENFORCEABLE_COST = 1.0  # source cost c for the enforceable comparison; not specified
EXP6_ENFORCEABLE_ETA = [0.5, 0.25]  # slack eta in k = ceil((1+eta) log(1/tau)/J); not specified
EXP6_ENFORCEABLE_TAU = [1e-3, 1e-6, 1e-12, 1e-24, 1e-48, 1e-96]  # tail masses for the enforceable comparison; not specified
EXP6_PRODUCER_PRIOR = 0.5  # producer state probability pi_0 (uniform producer prior, Appendix D.3)
EXP6_EFFORT_GRID_STEP = 0.01  # effort grid spacing d (Appendix G.2); H_g = (e^{kappa d} - 1)/d
EXP6_LP_PANEL_SIZES = [1, 2, 3]  # numbers of binary tests in the complete-liability linear programs; not specified
EXP6_LP_EFFORT_RANGE = (1.0, 5.0)  # range of per-test efforts drawn for the complete-liability programs; not specified
EXP6_AUDIT_RECORD_RANGE = (3, 6)  # range of record-alphabet sizes for the exponential-family audit; not specified
EXP6_AUDIT_MESSAGES = 3  # size of the payment menu's message set in the audit; not specified
EXP6_AUDIT_EFFORT_RANGE = (0.5, 4.0)  # range of exponential-family efforts in the audit; not specified
EXP6_G2_TAU = [0.05, 0.025, 0.01, 0.005, 0.001]  # tail masses of the finite comparison (Appendix G.2)
EXP6_ENVELOPE_CHARGE_WIDTH = 0.002  # half-width of the bounds L_t, U_t around R_t^0 (Appendix G.2)
EXP6_ENVELOPE_F_RANGE = (0.9, 1.1)  # setup-cost interval [F_-, F_+] (Appendix G.2)
EXP6_ENVELOPE_H_FACTOR = 1.05  # H_+ = factor * H_g (Appendix G.2)
EXP6_ENVELOPE_C_FACTOR = 1.02  # C_+ = factor * C (Appendix G.2)
