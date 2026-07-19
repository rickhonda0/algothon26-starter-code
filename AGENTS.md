# AGENTS.md — Algothon 2026 clean workspace

This is a **clean git worktree** (branch `workspace`) deliberately reset to the pristine
starter code + current data. The filesystem was reset; the agent's *knowledge was not*.
Deep context lives in the agent's memory and in the sibling main repo
(`../algothon26-starter-code`: `FINDINGS.md`, `analysis-archive/`, working VAR model).

## How to work here (READ FIRST — this is the working agreement)

The user felt they were losing understanding while the agent ran ahead. **The point of
this workspace is collaboration, not autopilot.** So:

- **Teach, don't just deliver.** Explain the idea and the intuition *before* writing code.
- **The user drives; the agent validates.** Use the agent to test ideas/theories, build
  algorithms once agreed, and check reasoning — NOT to unilaterally decide direction.
- **Visualise first.** Prefer plots and building intuition for how the time series behaves
  over silently emitting algorithms. Look at the data together.
- **Go one step at a time.** Small, understandable moves. Check in. Don't batch 10 analyses.
- **Be honest about uncertainty** — say what's validated vs. a guess.

## The goal

Competition: each day, `getMyPosition(prcSoFar)` returns integer share positions for 51
instruments. General round scores your algorithm on **hidden days beyond 750** (window
starts at days 751-800, widens +50/day to 751-1000). Run `python eval.py` to backtest.

## Scoring — what wins (from eval.py)

`Score = μ × SR²/(SR²+1)`  where μ = mean daily $ PnL, SR = annualised Sharpe (√250·μ/σ).
- Read it as "average daily profit, discounted by how erratic it is."
- Sharpe→fraction kept: 0.5→20%, 1→50%, 2→80%, 3→90%, 4-5→95%.
- **Rewards:** steady positive PnL; get Sharpe to ~2-3 (biggest lever), then grow μ (dollars).
- **Penalises:** losing (μ≤0 → you eat the full negative, no cushion); erratic PnL;
  overtrading (commissions bleed μ; ALGO 5× cheaper); breaching caps.
- Limits: ALGO (inst 0) $100k & 0.2bp comm; others $10k & 1bp. ≥$25k volume, ≤10 min.

## What we know so far (validated out-of-sample — see main repo FINDINGS.md)

- Data = 51 correlated Gaussian random walks, one common factor (~23-25% of variance),
  no single-name autocorrelation, no persistent per-name drift. It's simulated.
- **Most "obvious" edges are traps** — ALGO carry (Jensen artifact), pairs, vol premium,
  and ANY directional bet. Market direction flips regime-to-regime unpredictably
  (+2.9 / -6.3 / +3.0 bp per 250-day block), so net-long/short is a coin flip → be neutral.
- **The one real edge:** cross-asset lead-lag — today's returns ≈ B · yesterday's returns.
  A dollar-neutral ridge-VAR(1) harvests it. True-OOS score ~272, Sharpe ~3.1.
- **ALGO:** no standalone alpha, but the cheapest/highest-capacity factor hedge.

## Reproduce / validate

`python eval.py` scores the current `teamName.py`. The main repo has a faithful eval
replica `backtest(posfn, a, b)` for scoring arbitrary windows out-of-sample.
