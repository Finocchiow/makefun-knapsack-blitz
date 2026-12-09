#!/usr/bin/env python3
"""Exact 0/1 knapsack solver for make.fun's "0/1 Knapsack Blitz" bounty.

Reads one batch from /input/<id>.in and writes one answer per case to
/output/<id>.out (file I/O, not stdin/stdout, per the kit's RULES.txt).

Per case the solver picks the cheapest exact method for the bounds the case
meets (the rules guarantee at least one of them holds):
  * every usable item fits            -> sum of values (O(n))
  * n <= 30 usable items             -> meet in the middle
  * n * W small                       -> DP over capacities (weight DP)
  * n * total value small             -> DP over values (value DP)

Only the Python 3.13 standard library is used. Deterministic: two runs
produce byte-identical output.
"""

import bisect
import os
import sys


def _weight_dp(items, W):
    """DP over capacities. dp[c] = best value with weight exactly <= c.

    Implemented with list comprehensions + slice assignment, which is much
    faster than an explicit reverse loop in CPython.
    """
    dp = [0] * (W + 1)
    for w, v in items:
        # new dp[w+i] = max(dp[w+i], dp[i] + v); the comprehension reads the
        # pre-update dp on both sides, so no item is used twice.
        dp[w:] = [a if a >= b + v else b + v for a, b in zip(dp[w:], dp)]
    return dp[W]


def _value_dp(items, W, total_value):
    """DP over values. dp[v] = minimum weight achieving value v (W+1 = inf)."""
    INF = W + 1
    dp = [INF] * (total_value + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = [a if a <= b + w else b + w for a, b in zip(dp[v:], dp)]
    # Largest value achievable within capacity W.
    best = 0
    for v in range(total_value, -1, -1):
        if dp[v] <= W:
            best = v
            break
    return best


def _subsets(part, W):
    """All (weight, value) pairs of subsets of part, weights capped at W."""
    res = [(0, 0)]
    for w, v in part:
        res = res + [(pw + w, pv + v) for pw, pv in res if pw + w <= W]
    return res


def _meet_in_the_middle(items, W):
    """Exact meet in the middle for n <= 30."""
    half = len(items) // 2
    left = _subsets(items[:half], W)
    right = _subsets(items[half:], W)
    right.sort()
    # Prune right to strictly increasing values (prefix maxima).
    rw = []
    rv = []
    best = -1
    for w, v in right:
        if v > best:
            best = v
            rw.append(w)
            rv.append(v)
    ans = 0
    for w, v in left:
        i = bisect.bisect_right(rw, W - w) - 1
        if i >= 0:
            cand = v + rv[i]
            if cand > ans:
                ans = cand
    return ans


def _pareto_dp(items, W):
    """Fallback: non-dominated (weight, value) frontier. Correct for any
    case; used only when neither DP fits its bound (the rules guarantee
    that never happens on a hidden test, but a crash would fail the case
    outright while this still answers it)."""
    frontier = [(0, 0)]
    for w, v in items:
        cand = [(pw + w, pv + v) for pw, pv in frontier if pw + w <= W]
        merged = sorted(frontier + cand)
        new = []
        best = -1
        for pw, pv in merged:
            if pv > best:
                best = pv
                new.append((pw, pv))
        frontier = new
    return frontier[-1][1] if frontier else 0


def _reduce_by_weight(items, W):
    """Drop items no optimal solution can use: for each weight w, an
    optimal solution takes only the highest-value items of that weight,
    and at most W // w of them (more would exceed the capacity). This
    collapses cases with many duplicate weights (e.g. 20,000 items over
    weights 1..60) to a few hundred items without changing the answer.
    """
    groups = {}
    for w, v in items:
        groups.setdefault(w, []).append(v)
    out = []
    for w, vals in groups.items():
        vals.sort(reverse=True)
        keep = W // w
        out.extend((w, v) for v in vals[:keep])
    return out


def solve_case(items, W):
    """items: list of (weight, value). Returns the maximum total value.

    RULES.txt guarantees 1 <= weight <= 10**12 and 0 <= value <= 10**9,
    but zero-weight items are still handled defensively (a w == 0 item of
    positive value is always taken: it costs no capacity).
    """
    # Items heavier than W can never be used; value-0 items never raise the
    # answer. Dropping both is safe and shrinks every method below.
    usable = [(w, v) for w, v in items if w <= W and v > 0]
    # Zero-weight items of positive value are always taken.
    base = 0
    positive = []
    for w, v in usable:
        if w == 0:
            base += v
        else:
            positive.append((w, v))
    usable = positive
    n = len(usable)
    if n == 0:
        return base
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return base + total_v
    # Collapse duplicate weights (keeps the optimum, shrinks n a lot when
    # many items share a weight), then re-derive the totals.
    usable = _reduce_by_weight(usable, W)
    n = len(usable)
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    # Dropping items can only shrink the total weight: re-check all-fit.
    if total_w <= W:
        return base + total_v
    if n <= 30:
        return base + _meet_in_the_middle(usable, W)
    # Both DP costs are bounded on any case the rules allow: the rules
    # guarantee n*W <= 2_000_000 or n*total_v <= 2_000_000 (or a case
    # above). Pick the cheaper DP; fall back to the frontier otherwise.
    cost_w = n * W
    cost_v = n * total_v
    if W <= total_v and cost_w <= 4_000_000:
        return base + _weight_dp(usable, W)
    if cost_v <= 4_000_000:
        return base + _value_dp(usable, W, total_v)
    return base + _pareto_dp(usable, W)


def solve_all(numbers):
    """numbers: flat list of ints from the input file. Returns answer lines."""
    pos = 0
    t = numbers[pos]
    pos += 1
    answers = []
    for _ in range(t):
        n = numbers[pos]
        W = numbers[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            items.append((numbers[pos], numbers[pos + 1]))
            pos += 2
        answers.append(str(solve_case(items, W)))
    return answers


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
        _run_one(in_path, out_path)
        return
    # The grader mounts exactly one batch in /input, but process every
    # .in file present (sorted) so no batch is ever silently skipped.
    try:
        names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
    except FileNotFoundError:
        names = []
    if not names:
        return
    os.makedirs("/output", exist_ok=True)
    for in_name in names:
        stem = in_name[:-3]
        _run_one(os.path.join("/input", in_name),
                 os.path.join("/output", stem + ".out"))


def _run_one(in_path, out_path):
    with open(in_path, "rb") as fh:
        data = fh.read()
    numbers = list(map(int, data.split()))
    answers = solve_all(numbers)
    with open(out_path, "w") as fh:
        fh.write("\n".join(answers))
        if answers:
            fh.write("\n")


if __name__ == "__main__":
    main(sys.argv)
