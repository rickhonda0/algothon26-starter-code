import numpy as np
import pandas as pd
from teamName import getMyPosition as getPosition

nInst = 0
nt = 0

pricesFile = "./prices.txt"
numTestDays = 250

# parameter for scoring function
scoreDefaultParam = 1.0

# commission rates (0.0001 = 1bp)
# SPECIAL rate for instrument 0
defaultCommRate = 0.0001
inst0CommRate = 0.00002

# position limits (dollars)
# SPECIAL position limit for instrument 0
defaultDlrPosLimit = 10_000
inst0DlrPosLimit = 100_000

def loadPrices(fn):
    """
    Load prices from csv file (one instrument per column) and transpose into one instrument per row
    """
    global nt, nInst
    df = pd.read_csv(fn, sep=r"\s+", header=0, index_col=None)
    nt, nInst = df.shape
    return (df.values).T


def chargeFees(dvolumes, commRate):
    """
    Total commission for one day's trades.
    """
    return np.sum(dvolumes * commRate)


def score(mu, sigma, param=scoreDefaultParam):
    """
    Final score from the daily-PnL mean & std, plus a scoring parameter.
    """
    if mu <= 0 or sigma < 1e-10:
        return mu
    sr = np.sqrt(250) * mu / sigma
    frac = sr**2 / (sr**2 + param**2)
    return mu * frac

prcAll = loadPrices(pricesFile)
print(f"Loaded {nInst} instruments for {nt} days")

# initialise the per-instrument commissions and position limits
commRate = np.full(nInst, defaultCommRate)
commRate[0] = inst0CommRate
dlrPosLimit = np.full(nInst, defaultDlrPosLimit)
dlrPosLimit[0] = inst0DlrPosLimit

def backtest(prcHist, start, end, position_fn=getPosition, verbose=False):
    """
    Replay days [start, end] of prcHist and score the PnL - exactly like eval.py,
    but over an arbitrary window and for any strategy (position_fn).

    - Trades on days start .. end-1 (position_fn only ever sees past prices).
    - Day `end` is mark-only (positions held, just re-valued), like eval's final day.
    - Scores daily PnL for days start+1 .. end (day `start` is warm-up, skipped).
    Requires start >= 1 and end <= prcHist.shape[1].
    """

    # initial values
    cash = 0
    curPos = np.zeros(nInst)
    totDVolume = 0
    value = 0
    comm = 0
    ret = 0.0

    todayPLL = []
    for t in range(start, end + 1):
        # price history up to and including t, e.g. if t=500, gets first 500 days.
        # Always from day 0 - faithful to eval.py. To hide old data (rolling
        # window), slice prcHist BEFORE calling backtest (see walk_forward).
        prcHistSoFar = prcHist[:, :t]
        curPrices = prcHistSoFar[:, -1]

        # trading loop, do not do it on the very last day of the test
        if t < end:
            # get new positions
            newPosOrig = position_fn(prcHistSoFar)

            # clip to position limits, and enforce integer shares
            posLimits = (dlrPosLimit / curPrices).astype(int)
            newPos = np.clip(newPosOrig, -posLimits, posLimits).astype(int)
        else:
            # the final day is only used as 'mark' of final PnL
            newPos = np.array(curPos)

        # change in positions
        deltaPos = newPos - curPos
        
        cash -= curPrices.dot(deltaPos) + comm

        # calculate commissions
        dvolumes = curPrices * np.abs(deltaPos)
        dvolume = np.sum(dvolumes)
        totDVolume += dvolume
        comm = chargeFees(dvolumes, commRate)
            
        curPos = np.array(newPos)
        posValue = curPos.dot(curPrices)
        # PnL is the daily change in portfolio value (cash plus positions)
        todayPL = cash + posValue - value
        
        value = cash + posValue

        # calculate return (portfolio value over total dollar volume)
        ret = 0.0
        if totDVolume > 0:
            ret = value / totDVolume

        # skip the warm-up first day; score the rest
        if t > start:
            if verbose:
                print(
                    f"Day {t} value: {value:.2f} todayPL: ${todayPL:.2f} $-traded: {totDVolume:.0f} return: {ret:.5f}"
                )
            todayPLL.append(todayPL)
            
    pll = np.array(todayPLL)
    plmu, plstd = (np.mean(pll), np.std(pll))

    # calculate annualised Sharpe
    annSharpe = 0.0
    if plstd > 0:
        annSharpe = np.sqrt(250) * plmu / plstd

    scoreVal = score(plmu, plstd)

    return {
        "score": scoreVal,
        "mu": plmu,
        "std": plstd,
        "sharpe": annSharpe,
        "ret": ret,
        "dvol": totDVolume,
        "pnl": pll,
    }

# ---------------------------------------------------------------------------
# Walk-forward cross-validation
# ---------------------------------------------------------------------------
# backtest() scores ONE window. walk_forward() scores a strategy across MANY
# windows spread over the timeline, so you can see whether an edge is
# CONSISTENTLY positive (real) or flips sign window-to-window (luck / a hidden
# directional bet - the trap that a single-window backtest can't catch).
#
#   expanding : model sees ALL history from day 0; test windows slide forward.
#               Mirrors the real grader (its evaluation window widens over time).
#   rolling   : model is BLIND to data older than `train_window` days before each
#               window (we slice the price array per fold). Tests limited memory.

def make_folds(ntot, mode="expanding", test_size=50, step=50,
               train_window=250, min_history=250, n_folds=None):
    """List of (test_start, test_end) absolute day indices. First window starts
    at min_history (expanding) / train_window (rolling) so there's enough history
    to fit. Disjoint windows when step == test_size (default)."""
    first = min_history if mode == "expanding" else train_window
    folds = []
    t0 = first
    while t0 + test_size <= ntot:
        folds.append((t0, t0 + test_size))
        t0 += step
    return folds[:n_folds] if n_folds is not None else folds


def walk_forward(prcHist=None, position_fn=getPosition, mode="expanding",
                 test_size=50, step=50, train_window=250, min_history=250,
                 n_folds=None, verbose=True, label=None):
    """Score `position_fn` across walk-forward folds. Returns {folds, summary}."""
    if prcHist is None:
        prcHist = prcAll
    ntot = prcHist.shape[1]
    folds = make_folds(ntot, mode, test_size, step, train_window, min_history, n_folds)
    if not folds:
        raise ValueError("No folds fit - check nt vs min_history/train_window/test_size.")

    rows = []
    for (ts, te) in folds:
        if mode == "expanding":
            r = backtest(prcHist, ts, te, position_fn)
        elif mode == "rolling":
            a = ts - train_window
            if a < 0:
                continue
            r = backtest(prcHist[:, a:], ts - a, te - a, position_fn)  # hide days < a
        else:
            raise ValueError("mode must be 'expanding' or 'rolling'")
        rows.append({"test_start": ts, "test_end": te,
                     "mu": r["mu"], "sharpe": r["sharpe"], "score": r["score"]})

    df = pd.DataFrame(rows)
    summary = _summarize(df, mode, label or getattr(position_fn, "__name__", "strategy"))
    if verbose:
        _print_report(df, summary)
    return {"folds": df, "summary": summary}


def _summarize(df, mode, label):
    scores = df["score"].values
    signs = np.sign(scores)
    flips = int(np.sum(signs[1:] != signs[:-1]))           # regime-sensitivity tell
    frac_pos = float((scores > 0).mean())
    min_sc = float(scores.min())
    if min_sc > 0:
        verdict = "ROBUST (positive in every fold)"
    elif frac_pos >= 0.7:
        verdict = "MOSTLY ROBUST"
    elif flips >= max(2, len(scores) // 2):
        verdict = "FRAGILE - sign flips like a directional bet"
    else:
        verdict = "WEAK / NEGATIVE"
    return {"label": label, "mode": mode, "n_folds": len(scores),
            "frac_positive": frac_pos, "sign_flips": flips,
            "mean_score": float(scores.mean()), "median_score": float(np.median(scores)),
            "min_score": min_sc, "mean_sharpe": float(df["sharpe"].mean()),
            "verdict": verdict}


def _print_report(df, s):
    print("\n" + "=" * 72)
    print(f"WALK-FORWARD ({s['mode']})  -  {s['label']}")
    print("=" * 72)
    show = df.copy()
    show["window"] = show["test_start"].astype(str) + "-" + show["test_end"].astype(str)
    print(show[["window", "mu", "sharpe", "score"]].to_string(
        index=False, float_format=lambda x: f"{x:9.2f}"))
    print("-" * 72)
    print(f"folds: {s['n_folds']}   positive: {s['frac_positive']*100:.0f}%   "
          f"sign-flips: {s['sign_flips']}")
    print(f"score  mean={s['mean_score']:.1f}  median={s['median_score']:.1f}  "
          f"min={s['min_score']:.1f}   mean Sharpe={s['mean_sharpe']:.2f}")
    print(f"VERDICT: {s['verdict']}")


def compare_strategies(strategies, prcHist=None, mode="expanding", test_size=50,
                       step=50, train_window=250, min_history=250, n_folds=None):
    """strategies: {name: position_fn}. Runs each over IDENTICAL folds, prints a
    ranking by worst-fold score (the honest 'does it always work?' metric)."""
    rows = []
    for name, fn in strategies.items():
        res = walk_forward(prcHist, fn, mode, test_size, step, train_window,
                           min_history, n_folds, verbose=False, label=name)
        rows.append(res["summary"])
    comp = pd.DataFrame(rows).sort_values("min_score", ascending=False)
    print("\n" + "=" * 92)
    print(f"STRATEGY COMPARISON  (walk-forward {mode}, {len(rows)} strategies) - ranked by worst-fold score")
    print("=" * 92)
    print(comp[["label", "n_folds", "frac_positive", "sign_flips",
                "mean_score", "min_score", "mean_sharpe", "verdict"]].to_string(
        index=False, float_format=lambda x: f"{x:8.2f}"))
    return comp


if __name__ == "__main__":
    # 1) Correctness checkpoint: reproduce eval.py exactly on the last window.
    res = backtest(prcAll, nt - numTestDays, nt, verbose=False)
    print("===== eval.py checkpoint =====")
    print(f"mean(PL): {res['mu']:.1f}   StdDev(PL): {res['std']:.2f}   "
          f"annSharpe: {res['sharpe']:.2f}   Score: {res['score']:.2f}")

    # 2) Walk-forward demo on the current strategy (starter stub by default).
    walk_forward(prcAll, getPosition, mode="expanding")
    walk_forward(prcAll, getPosition, mode="rolling")

    # 3) Compare strategies over identical folds.
    def flat(prc):                       # trades nothing - sanity baseline
        return np.zeros(prc.shape[0], dtype=int)
    compare_strategies({"starter-momentum": getPosition, "flat": flat})


