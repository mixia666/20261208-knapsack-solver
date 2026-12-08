"""Exact 0/1 knapsack solver.

Reads the batch of cases from the input directory and writes one answer
per line to the output directory. The directories come from
MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR when set (the grader's mounts:
"/input" and "/output" in its container, a host directory on the process
driver), falling back to /input and /output. Standard library only,
deterministic, no network.

Adaptive exact methods, chosen per case (every case meets at least one
of the competition's four bounds):
  * all usable items fit            -> their total value
  * n <= 30 and both DPs too big    -> meet in the middle
  * n * W small                     -> DP over capacities
  * n * total value small           -> DP over values
  * otherwise (defensive fallback)  -> Pareto-frontier merge

Before a DP runs, items are pruned per the DP's own dimension: a solution
holds at most W // w items of weight w (weight DP), respectively at most
total_v // v items of value v (value DP), so only the best that many of
each weight / the lightest that many of each value can occur in an
optimal solution. The DP inner loops are list comprehensions over slices.
"""

import os
from bisect import bisect_right

INF = 1 << 62


def dp_weight(items, W):
    """Max value with weight <= W. dp[i] = best value with capacity i."""
    dp = [0] * (W + 1)
    for w, v in items:
        # RHS lists are built before the slice assignment, so the update
        # is safe in place.
        dp[w:] = [a if a >= b else b
                  for a, b in zip(dp[w:], map(v.__add__, dp[:W + 1 - w]))]
    return dp[W]


def dp_value(items, W, total_v):
    """Max value with weight <= W. dp[v] = min weight reaching value v."""
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = [a if a <= b else b
                  for a, b in zip(dp[v:], map(w.__add__, dp[:total_v + 1 - v]))]
    return max([i for i, d in enumerate(dp) if d <= W], default=0)


def _subsets(part, W):
    """All (weight, value) subset sums of part with weight <= W,
    pruned to the Pareto-optimal ones, sorted by weight with strictly
    increasing value."""
    sums = [(0, 0)]
    for w, v in part:
        sums += [(sw + w, sv + v) for sw, sv in sums if sw + w <= W]
    sums.sort()
    pruned = []
    best = -1
    for sw, sv in sums:
        if sv > best:
            pruned.append((sw, sv))
            best = sv
    return pruned


def mitm(items, W):
    """Meet in the middle for n <= 30."""
    n = len(items)
    half = n // 2
    right = _subsets(items[half:], W)
    rw = [p[0] for p in right]
    rv = [p[1] for p in right]
    ans = 0
    for sw, sv in _subsets(items[:half], W):
        i = bisect_right(rw, W - sw) - 1
        if i >= 0:
            tot = sv + rv[i]
            if tot > ans:
                ans = tot
    return ans


def frontier(items, W):
    """Pareto-frontier merge. Defensive fallback for cases where both
    DP tables would be huge."""
    pairs = [(0, 0)]
    for w, v in items:
        cand = [(pw + w, pv + v) for pw, pv in pairs if pw + w <= W]
        merged = []
        i = j = 0
        lp, lc = len(pairs), len(cand)
        while i < lp and j < lc:
            if pairs[i][0] < cand[j][0]:
                merged.append(pairs[i])
                i += 1
            else:
                merged.append(cand[j])
                j += 1
        if i < lp:
            merged += pairs[i:]
        if j < lc:
            merged += cand[j:]
        pruned = []
        best = -1
        for pw, pv in merged:
            if pv > best:
                pruned.append((pw, pv))
                best = pv
        pairs = pruned
    return pairs[-1][1] if pairs else 0


def prune_by_weight(items, W):
    """Keep, per weight w, only the top W // w items by value."""
    byw = {}
    for w, v in items:
        byw.setdefault(w, []).append(v)
    kept = []
    for w, vs in byw.items():
        k = W // w
        if len(vs) > k:
            vs.sort(reverse=True)
            vs = vs[:k]
        kept.extend((w, v) for v in vs)
    return kept


def prune_by_value(items, total_v):
    """Keep, per value v, only the lightest total_v // v items."""
    byv = {}
    for w, v in items:
        byv.setdefault(v, []).append(w)
    kept = []
    for v, ws in byv.items():
        k = total_v // v
        if len(ws) > k:
            ws.sort()
            ws = ws[:k]
        kept.extend((w, v) for w in ws)
    return kept


def solve_case(items, W):
    """items: usable items (weight <= W, value > 0)."""
    n = len(items)
    if n == 0 or W == 0:
        return 0
    if n == 1:
        return items[0][1]
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    cost_w = n * (W + 1)
    cost_v = n * (total_v + 1)
    if n <= 30 and min(cost_w, cost_v) > 100000:
        return mitm(items, W)
    if min(cost_w, cost_v) <= 4000000:
        if cost_w <= cost_v:
            return dp_weight(prune_by_weight(items, W), W)
        return dp_value(prune_by_value(items, total_v), W, total_v)
    return frontier(items, W)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = os.listdir(in_dir)
    in_name = names[0]
    with open(in_dir + "/" + in_name, "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    p = 0
    t = nums[p]
    p += 1
    out = []
    for _ in range(t):
        n = nums[p]
        w_cap = nums[p + 1]
        p += 2
        items = []
        for _ in range(n):
            w = nums[p]
            v = nums[p + 1]
            p += 2
            if w <= w_cap and v:
                items.append((w, v))
        out.append(str(solve_case(items, w_cap)))
    os.makedirs(out_dir, exist_ok=True)
    out_name = in_name[:-3] + ".out" if in_name.endswith(".in") else in_name + ".out"
    with open(out_dir + "/" + out_name, "w") as f:
        f.write("\n".join(out))
        f.write("\n")


if __name__ == "__main__":
    main()
