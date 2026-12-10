# Guide for coding agents

Implements the numerical verification of *Correlated Risk in Agentic Liability* (Shuo Li Liu, 2026, arXiv:2612.13783): ES-based robust pricing with evidence, Propositions 1-5 and 8, Figure 1, Appendix C/D/G tables. All economies are synthetic; no market data and no API keys are needed.

## Layout
- `src/`: flat modules. `es.py` (exact discrete ES), `robust_es.py` (cvxpy epigraph LPs for static/contingent charges, endpoints), `information.py` (overlap, Chernoff information, binomial record laws), `private_production.py` (Appendix D constructions and audits), `reporting.py` (writes results), `config.py` (every parameter, with meaning and source).
- `data/generate_synthetic.py`: synthetic economies and record laws.
- `exp/exp{1..6}_*.py`: experiment scripts, run as `python -m exp.<name>` from the repository root.
- `tests/`: `test_core.py` (unit tests on small inputs), `test_experiments.py` (paper-property checks of each workflow).
- `results/`: aggregate CSV/JSON tables and PNG figures, plus `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest` (equivalently `python -m pytest -m "not market_data"`; there are no market-data tests)
- Experiments: `python -m exp.exp1_baseline` ... `python -m exp.exp6_private_production`, or `bash reproduce.sh`. They already run the full paper configuration.

## Conventions
- Parameters live only in `src/config.py` as module-level variables.
- Synthetic data only through `data/generate_synthetic.py`; if market data were added it must go through `data/data_loader.py`, with keys in an uncommitted `.env`.
- Never commit time series or `.html` plots; `results/` holds aggregate tables and static figures only.
- Experiment commands overwrite the files in `results/`; after a rerun, check the numbers and verdicts in `results/RESULTS.md` against the new files and update them by hand.
