import os
import sys
from bisect import bisect_right


def dp_capacity(ws, vs, W):
    # ws sorted ascending; bound each row by cumulative weight.
    dp = [0] * (W + 1)
    cum = 0
    for w, v in zip(ws, vs):
        cum += w
        hi = W if cum > W else cum
        # dp[c] = max(dp[c], dp[c-w] + v) for c = hi .. w
        seg = dp[w:hi + 1]
        cand = [x + v for x in dp[:hi + 1 - w]]
        dp[w:hi + 1] = list(map(max, seg, cand))
    # Cells above the running cumulative weight stay stale-low, so the
    # answer is the max over all cells, not dp[W].
    return max(dp)


def dp_value(ws, vs, W, V):
    # dp[x] = min weight achieving value x (capped at W+1 = unreachable).
    INF = W + 1
    dp = [INF] * (V + 1)
    dp[0] = 0
    # Group items by value. A group of value v with weights sorted ascending
    # has min weight P[k] for taking k of them (prefix sums, convex in k),
    # so the bounded transition newdp[x] = min_k dp[x-kv] + P[k] has a
    # monotone argmin and is done by divide and conquer.
    groups = {}
    for w, v in zip(ws, vs):
        g = groups.get(v)
        if g is None:
            groups[v] = [w]
        else:
            g.append(w)
    cum = 0
    for v, grp in groups.items():
        if len(grp) == 1:
            w = grp[0]
            cum += v
            hi = V if cum > V else cum
            seg = dp[v:hi + 1]
            cand = [x + w for x in dp[:hi + 1 - v]]
            dp[v:hi + 1] = list(map(min, seg, cand))
            continue
        grp.sort()
        P = [0]
        s = 0
        for w in grp:
            s += w
            P.append(s)
        c = len(grp)
        cum += v * c
        hi = V if cum > V else cum
        ndp = dp[:]
        for r in range(v):
            kmax = (hi - r) // v
            if kmax < 0:
                break
            stack = [(0, kmax, 0, kmax)]
            while stack:
                lo, hi_k, olo, ohi = stack.pop()
                if lo > hi_k:
                    continue
                mid = (lo + hi_k) >> 1
                base = r + mid * v
                jstart = olo if olo > mid - c else mid - c
                jend = mid if mid < ohi else ohi
                best = 1 << 62
                bestj = jstart
                for j in range(jstart, jend + 1):
                    dj = dp[r + j * v]
                    if dj <= W:
                        val = dj + P[mid - j]
                        if val < best:
                            best = val
                            bestj = j
                if best < ndp[base]:
                    ndp[base] = best if best <= W else INF
                stack.append((lo, mid - 1, olo, bestj))
                stack.append((mid + 1, hi_k, bestj, ohi))
        dp = ndp
    ans = V
    while dp[ans] > W:
        ans -= 1
    return ans


def pareto(ws, vs, W):
    # Nondominated (weight, value) frontier, weights ascending, values
    # strictly increasing. Merge the frontier with its shift by each item.
    pw = [0]
    pv = [0]
    for w, v in zip(ws, vs):
        nw = []
        nv = []
        i = 0
        j = 0
        m = len(pw)
        best = -1
        while i < m or j < m:
            if j >= m or (i < m and pw[i] <= pw[j] + w):
                cw = pw[i]
                cv = pv[i]
                i += 1
            else:
                cw = pw[j] + w
                if cw > W:
                    j = m
                    continue
                cv = pv[j] + v
                j += 1
            if cv > best:
                if nw and nw[-1] == cw:
                    nv[-1] = cv
                else:
                    nw.append(cw)
                    nv.append(cv)
                best = cv
        pw = nw
        pv = nv
    return pv[-1]


def mitm(ws, vs, W):
    n = len(ws)
    n1 = n // 2
    # Enumerate second half subsets with weight <= W.
    pairs = [(0, 0)]
    for i in range(n1, n):
        w = ws[i]
        v = vs[i]
        pairs += [(pw + w, pv + v) for pw, pv in pairs if pw + w <= W]
    pairs.sort()
    bw = []
    bv = []
    best = -1
    for w, v in pairs:
        if v > best:
            bw.append(w)
            bv.append(v)
            best = v
    # Enumerate first half subsets with weight <= W.
    pairs = [(0, 0)]
    for i in range(n1):
        w = ws[i]
        v = vs[i]
        pairs += [(pw + w, pv + v) for pw, pv in pairs if pw + w <= W]
    ans = 0
    for w, v in pairs:
        j = bisect_right(bw, W - w) - 1
        tot = v + bv[j]
        if tot > ans:
            ans = tot
    return ans


def solve_case(items, W):
    # items: list of (w, v) usable (w <= W, v > 0), unsorted.
    if not items:
        return 0
    items.sort(key=lambda p: (p[0], -p[1]))
    # Keep only the top W//w values per weight: more copies can never fit.
    ws = []
    vs = []
    tw = 0
    tv = 0
    i = 0
    n0 = len(items)
    while i < n0:
        w = items[i][0]
        keep = W // w
        j = i
        while j < n0 and items[j][0] == w and keep:
            v = items[j][1]
            ws.append(w)
            vs.append(v)
            tw += w
            tv += v
            keep -= 1
            j += 1
        while j < n0 and items[j][0] == w:
            j += 1
        i = j
    if tw <= W:
        return tv
    n = len(ws)
    # Cost model (calibrated constants, in rough cell units).
    cap_cost = n * W
    val_cost = n * tv
    if n <= 34:
        mitm_cost = (1 << (n // 2 + 1)) * 3
    else:
        mitm_cost = None
    if mitm_cost is not None and mitm_cost <= cap_cost and mitm_cost <= val_cost:
        return mitm(ws, vs, W)
    if cap_cost > 4000000 and val_cost > 4000000:
        # Outside the stated bounds; the frontier method stays exact.
        return pareto(ws, vs, W)
    if cap_cost <= val_cost:
        return dp_capacity(ws, vs, W)
    return dp_value(ws, vs, W, tv)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out = []
    for _ in range(t):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        items = []
        tw = 0
        tv = 0
        for _ in range(n):
            w = nums[pos]
            v = nums[pos + 1]
            pos += 2
            if w <= W and v:
                items.append((w, v))
                tw += w
                tv += v
        if tw <= W:
            out.append(str(tv))
        else:
            out.append(str(solve_case(items, W)))
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
