# Correlated Risk in Agentic Liability — numerical replication

Paper: **Correlated Risk in Agentic Liability**, Shuo Li Liu, November 2026 (arXiv:2612.13783, https://arxiv.org/abs/2612.13783).

The paper prices claims and producer compensation jointly for a fixed covered book under Knightian uncertainty about states and joint loss laws, using expected shortfall (ES) at tail mass tau. This repository verifies its propositions and reproduces its worked examples, Figure 1 and the Appendix C/D/G tables on fully synthetic economies. No market data is used, so there is no `.env` or data loader; `data/generate_synthetic.py` builds the economies and record laws.

## Experiments

| Module | Content | Paper reference |
|---|---|---|
| `exp.exp1_baseline` | Baseline robust ES pricing; two-state Bernoulli and three-state exclusion examples; Proposition 1 | Section 2, Section 3.1 |
| `exp.exp2_procurement` | Inverse-logarithmic ceiling of enforceable evidence | Proposition 2, Section 3.2, Appendix A.4-A.5 |
| `exp.exp3_testing_depth` | Optimal testing depth with source-level labeling errors | Proposition 8, Appendix A.6 |
| `exp.exp4_contamination` | Common-failure contamination, funding threshold, Figure 1 | Proposition 4, Section 4.2, Appendices B, C |
| `exp.exp5_shared_error` | Shared interpretation error | Proposition 3, Section 4.1 |
| `exp.exp6_private_production` | Linear private-production funding bound and its sharpness | Proposition 5, Appendices D, G |

Layout: `src/` (ES routines, robust/contingent LPs, information measures, private-production construction, `config.py` with all parameters), `data/generate_synthetic.py` (economies and record laws), `exp/` (one script per experiment), `tests/`, `results/` (aggregate tables, `.png` figures, `RESULTS.md`).

## Usage

```bash
pip install -r requirements.txt
python -m pytest                      # all tests
python -m exp.exp1_baseline           # likewise exp2_procurement ... exp6_private_production
bash reproduce.sh                     # tests + all experiments (about one minute)
```

Every experiment runs its full configuration by default (about 50 s in total on 4 CPUs) and overwrites its files in `results/`. Findings, deviations and non-reproduced items are in `results/RESULTS.md`.
