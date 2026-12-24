"""Exact tests behind the CI gate's verdict (pure Python, no numpy or JAX).

The gate runs the baseline and the candidate on the same cells and the same seeds, so each
(cell, seed) is a PAIR of outcomes. A pair where exactly one checkpoint falls is
discordant: ``up`` when the candidate falls and the baseline survived, ``down`` the other
way round. Under "the candidate is no worse than the baseline", a discordant pair is at
most a fair coin flip, which gives an exact one-sided sign test (McNemar's test in its
exact form) that needs no normal approximation and is valid at n = 2.

The verdict combines two families, each at alpha / 2, so the build's false-alarm
probability stays at or below alpha whatever the number of cells:

  * pooled: one sign test over every discordant pair in the battery (most power when a
    regression is spread thin, or concentrated in one cell while the rest are quiet);
  * per cell: one sign test per cell, Holm-adjusted across cells (catches one badly
    regressed cell even when other cells improved and cancel it out of the pooled count).

``pooled_test="t"`` swaps the pooled sign test for the paired t statistic with a
calibrated p-value (``paired_t_p``). It has more power on the same seeds, but the alpha
bound above then holds only when pairs disagree about equally often in every cell. The
per-cell tests do not change.

When an evaluator only reports per-cell fall counts (no per-seed outcomes), the pairing is
unknown and each test falls back to the one-sided Fisher exact test on the counts, which
is valid but has less power. The report names the method used.
"""
from __future__ import annotations

import math
from functools import lru_cache

DEFAULT_ALPHA = 0.05
POOLED_TESTS = ("sign", "t")
# Smaller escalations look after fewer than 8 seeds and give up on real regressions.
MIN_EARLY_STOP = 32


def binom_sf(k: int, n: int, p: float = 0.5) -> float:
    """P(X >= k) for X ~ Binomial(n, p), computed in log space (stable for large n)."""
    k, n = int(k), int(n)
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
             + i * lp + (n - i) * lq for i in range(k, n + 1)]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def sign_test_p(up: int, down: int) -> float:
    """One-sided exact sign test: P(at least ``up`` of the ``up + down`` discordant pairs
    go against the candidate, if each pair were a fair coin). 1.0 when nothing is
    discordant (identical outcomes are never evidence of a regression)."""
    up, down = int(up), int(down)
    if up < 0 or down < 0:
        raise ValueError("discordant counts must be >= 0")
    return binom_sf(up, up + down, 0.5)


@lru_cache(maxsize=4096)
def paired_t_p(up: int, down: int, n: int) -> float:
    """One-sided p-value of the paired t statistic over ``n`` pairs, calibrated
    instead of read from the t table, which is too optimistic when falls are rare (4 vs 0
    in 120 pairs: table 0.022, calibrated 0.027).

    On 0/1 outcomes the paired t orders results exactly as (up - down) / sqrt(up + down).
    The p-value is the chance of a result at least that extreme when both checkpoints are
    equal, maximised over the unknown share of pairs that disagree. That is
    valid when all pairs share one such chance, NOT for every mix of cells: if exactly 5 of
    120 pairs always disagree, 5 vs 0 happens 3.1% of the time but gets p < 0.025. A
    version valid for every mix has less power than the sign test, so it is not offered."""
    up, down, n = int(up), int(down), int(n)
    if up < 0 or down < 0 or up + down > n:
        raise ValueError("discordant counts must be >= 0 and sum to at most n")
    if up <= down:
        return 1.0
    lf = [math.lgamma(i + 1) for i in range(n + 1)]
    d2, m0 = (up - down) ** 2, up + down
    tail = [0.0] * (n + 1)               # P(at least as extreme | m discordant pairs)
    for m in range(1, n + 1):
        lead = math.isqrt((d2 * m - 1) // m0) + 1      # smallest up - down that qualifies
        k = (m + lead + 1) // 2
        if k <= m:
            term = math.exp(lf[m] - lf[k] - lf[m - k] - m * math.log(2.0))
            while term > 1e-18 and k <= m:
                tail[m] += term
                term *= (m - k) / (k + 1)
                k += 1
    comb = [lf[n] - lf[m] - lf[n - m] for m in range(n + 1)]
    steps = int(6.3 * math.sqrt(n)) + 1   # spacing well below the binomial's spread
    worst = tail[n]                       # every pair disagrees
    for i in range(1, steps):
        q = math.sin(i * math.pi / (2 * steps)) ** 2
        lq, lr = math.log(q), math.log1p(-q)
        worst = max(worst, sum(math.exp(comb[m] + m * lq + (n - m) * lr) * tail[m]
                               for m in range(1, n + 1) if tail[m]))
    return min(1.0, worst)


def fisher_one_sided(cand_falls: int, cand_n: int, base_falls: int, base_n: int) -> float:
    """One-sided Fisher exact test that the candidate's fall rate exceeds the baseline's:
    P(candidate falls >= observed | both margins), hypergeometric upper tail."""
    a, n1, b, n2 = int(cand_falls), int(cand_n), int(base_falls), int(base_n)
    if not (0 <= a <= n1 and 0 <= b <= n2):
        raise ValueError("falls must lie in [0, n]")
    k, n = a + b, n1 + n2
    if k == 0 or k == n:
        return 1.0

    def log_pmf(x):
        return (_log_comb(n1, x) + _log_comb(n2, k - x) - _log_comb(n, k))

    hi = min(n1, k)
    terms = [log_pmf(x) for x in range(a, hi + 1)]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def holm_adjust(pvals) -> list:
    """Holm step-down adjusted p-values (same order as the input). Controls the
    family-wise error rate under any dependence between the tests."""
    p = [float(x) for x in pvals]
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    adj = [1.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def min_detectable_up(n_pairs: int, alpha: float, test: str = "sign") -> int | None:
    """Smallest number of discordant 'candidate falls' pairs (with zero the other way)
    that ``test`` over ``n_pairs`` pairs can call significant at ``alpha``; None when
    even a clean sweep cannot (too few seeds for that alpha)."""
    for up in range(1, int(n_pairs) + 1):
        if (paired_t_p(up, 0, n_pairs) if test == "t" else sign_test_p(up, 0)) < alpha:
            return up
    return None


def cell_test(base: dict, cand: dict) -> dict:
    """Test one cell. ``base``/``cand`` carry ``falls``, ``n`` and optionally ``outcomes``
    (a per-seed 0/1 list in seed order). Returns the discordant counts (None when the
    pairing is unknown), the one-sided p-value and the method."""
    bo, co = base.get("outcomes"), cand.get("outcomes")
    if bo is not None and co is not None and len(bo) == len(co):
        up = sum(1 for b, c in zip(bo, co) if c and not b)
        down = sum(1 for b, c in zip(bo, co) if b and not c)
        return {"up": up, "down": down, "p": sign_test_p(up, down),
                "method": "paired-sign"}
    return {"up": None, "down": None,
            "p": fisher_one_sided(cand["falls"], cand["n"], base["falls"], base["n"]),
            "method": "fisher"}


def escalation_candidates(decision: dict, tolerance: float = 0.0) -> list:
    """Cells worth re-running on fresh seeds: the candidate fell more often but the first
    stage could not call it (too few seeds). Significant cells are already decided."""
    return [t["id"] for t in decision["cells"]
            if t["delta"] > tolerance + 1e-12 and not t["significant"]]


def early_looks(n: int) -> tuple:
    """(seeds so far, share of stage 2's alpha) for each look of an early-stopping
    escalation: a quarter of ``n``, half of it, and 25% more than ``n`` for unclear cases."""
    n = int(n)
    if n < MIN_EARLY_STOP:
        raise ValueError(f"early stopping needs at least {MIN_EARLY_STOP} escalation seeds")
    return ((n // 4, 0.1), (n // 2, 0.2), (n + n // 4, 0.7))


@lru_cache(maxsize=4096)
def _up_needed(m: int, alpha: float) -> int:
    """Fewest of ``m`` discordant pairs that must go against the candidate for p < alpha."""
    return next((up for up in range(m // 2, m + 1) if sign_test_p(up, m - up) < alpha), m + 1)


def _chance_at_last_look(up: int, down: int, n: int, left: int, alpha: float) -> float:
    """Rough chance that a test reaches ``alpha`` after ``left`` more pairs if the trend so
    far continues. It only decides when to give up, so it cannot add a false alarm."""
    pu, pd = (up + 0.5) / (n + 1), (down + 0.5) / (n + 1)
    m = round(up + down + (pu + pd) * left)
    gap = 2 * _up_needed(m, alpha) - m - (up - down) - (pu - pd) * left
    spread = math.sqrt(2.0 * left * max(pu + pd - (pu - pd) ** 2, 1e-9))
    return 0.5 * math.erfc(gap / spread)


def _hopeless(pairs, n: int, last: int, alpha: float) -> bool:
    """No test, pooled or per cell, has a 5% chance of flagging at the last look."""
    tests = [cell_test(b, c) for _, b, c in pairs]
    if any(t["up"] is None for t in tests):
        return False                       # pairing unknown: no trend to project
    k, left, half = len(tests), last - n, alpha / 2.0
    up, down = sum(t["up"] for t in tests), sum(t["down"] for t in tests)
    return (_chance_at_last_look(up, down, n * k, left * k, half) < 0.05
            and all(_chance_at_last_look(t["up"], t["down"], n, left, half / k) < 0.05
                    for t in tests))


def _merge(old: dict, new: dict) -> dict:
    out = {"falls": old["falls"] + new["falls"], "n": old["n"] + new["n"]}
    if old.get("outcomes") is not None and new.get("outcomes") is not None:
        out["outcomes"] = [*old["outcomes"], *new["outcomes"]]
    return out


def _early_stage2(suspects, run_stage2, looks, alpha, tolerance, pooled_test):
    """(decision, seeds used): decide at each look, stop on a regression or when hopeless."""
    pairs, done, last = None, 0, looks[-1][0]
    for n, share in looks:
        new = run_stage2(suspects, done, n)
        pairs = new if pairs is None else [(i, _merge(b, b2), _merge(c, c2))
                                           for (i, b, c), (_, b2, c2) in zip(pairs, new)]
        done = n
        s2 = decide(pairs, alpha=alpha * share, tolerance=tolerance, pooled_test=pooled_test)
        if s2["regressed"] or n == last or _hopeless(pairs, n, last, alpha * looks[-1][1]):
            return s2, n


def two_stage(stage1_pairs, run_stage2, alpha: float = DEFAULT_ALPHA,
              tolerance: float = 0.0, pooled_test: str = "sign",
              early_stop: int | None = None) -> dict:
    """Adaptive gate: decide on the battery's seeds, then re-run only the suspect cells on
    FRESH seeds and decide again.

    Each stage gets alpha/2. Stage 2 sees only new, independent seeds, so choosing which
    cells to escalate from stage-1 data does not bias it, and by the union bound the
    overall false-alarm probability is at most alpha. ``run_stage2(cell_ids)`` returns the
    stage-2 pairs (same shape as ``stage1_pairs``) for those cells; it is not called when
    nothing is suspect.

    ``early_stop=n`` (the escalation size) looks at stage 2 as it runs (``early_looks``) and
    stops once it is clear. Each look spends its own share of stage 2's alpha, so the bound
    holds by the same union argument. ``run_stage2(cell_ids, start, stop)`` then returns
    only fresh seeds ``start`` to ``stop - 1``."""
    s1 = decide(stage1_pairs, alpha=alpha / 2.0, tolerance=tolerance,
                pooled_test=pooled_test)
    suspects = escalation_candidates(s1, tolerance)
    s2, used = None, 0
    if suspects and early_stop is not None:
        s2, used = _early_stage2(suspects, run_stage2, early_looks(early_stop), alpha / 2.0,
                                 tolerance, pooled_test)
    elif suspects:
        s2 = decide(run_stage2(suspects), alpha=alpha / 2.0, tolerance=tolerance,
                    pooled_test=pooled_test)
    return {"stage1": s1, "stage2": s2, "escalated": suspects,
            "stage2_seeds": used if early_stop is not None else None,
            "regressed": bool(s1["regressed"] or (s2 is not None and s2["regressed"]))}


def decide(pairs, alpha: float = DEFAULT_ALPHA, tolerance: float = 0.0,
           pooled_test: str = "sign") -> dict:
    """The gate verdict over all cells.

    ``pairs`` is a list of (cell_id, base_cell, cand_cell). A cell is flagged when its
    Holm-adjusted p is below alpha/2 and its fall-rate increase exceeds ``tolerance``; the
    battery is flagged when the pooled p is below alpha/2 and the pooled fall-rate
    increase exceeds ``tolerance``. ``pooled_test`` picks the pooled p-value: ``sign`` or
    ``t`` (``paired_t_p``). ``regressed`` is either. Returns per-cell results in
    input order plus the pooled block."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0")
    if pooled_test not in POOLED_TESTS:
        raise ValueError(f"pooled_test must be one of {POOLED_TESTS}")
    half = alpha / 2.0
    cells = []
    for cid, b, c in pairs:
        t = cell_test(b, c)
        n_b, n_c = max(int(b["n"]), 1), max(int(c["n"]), 1)
        t["id"] = cid
        t["delta"] = c["falls"] / n_c - b["falls"] / n_b
        cells.append(t)
    adj = holm_adjust([t["p"] for t in cells]) if cells else []
    for t, a in zip(cells, adj):
        t["p_holm"] = a
        t["significant"] = bool(a < half and t["delta"] > tolerance + 1e-12)

    paired = all(t["method"] == "paired-sign" for t in cells) and bool(cells)
    tot_b = sum(int(b["falls"]) for _, b, _ in pairs)
    tot_c = sum(int(c["falls"]) for _, _, c in pairs)
    n_b = sum(int(b["n"]) for _, b, _ in pairs)
    n_c = sum(int(c["n"]) for _, _, c in pairs)
    if paired:
        up = sum(t["up"] for t in cells)
        down = sum(t["down"] for t in cells)
        p_pool = paired_t_p(up, down, n_c) if pooled_test == "t" else sign_test_p(up, down)
    else:
        up = down = None
        p_pool = fisher_one_sided(tot_c, n_c, tot_b, n_b) if n_b and n_c else 1.0
    pooled_delta = (tot_c / n_c - tot_b / n_b) if n_b and n_c else 0.0
    pooled_sig = bool(p_pool < half and pooled_delta > tolerance + 1e-12)
    per_seed_pairs = (n_c // max(len(cells), 1)) if cells else 0
    return {
        "method": (("paired t, calibrated p (pooled) + exact sign test (Holm per cell)"
                    if pooled_test == "t" else
                    "paired exact sign test (pooled + Holm per cell)") if paired else
                   "one-sided Fisher exact test (pooled + Holm per cell; per-seed "
                   "outcomes unavailable)"),
        "alpha": alpha,
        "cells": cells,
        "pooled": {"up": up, "down": down, "p": p_pool, "delta": pooled_delta,
                   "significant": pooled_sig},
        "regressed": pooled_sig or any(t["significant"] for t in cells),
        # what this run could have detected at all, so a pass is read for what it is
        "min_up_per_cell": min_detectable_up(per_seed_pairs, half / max(len(cells), 1)),
        "min_up_pooled": min_detectable_up(n_c, half, pooled_test if paired else "sign"),
    }
