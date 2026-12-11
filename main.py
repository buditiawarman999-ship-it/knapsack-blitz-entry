import os
from bisect import bisect_right


def dp_capacity(ws, vs, W):
    # ws sorted ascending; bound each row by cumulative weight. Cells above
    # the running cumulative weight stay stale-low, so answer is max(dp).
    dp = [0] * (W + 1)
    cum = 0
    for w, v in zip(ws, vs):
        cum += w
        hi = W if cum > W else cum
        dp[w:hi + 1] = [a if a >= b + v else b + v
                        for a, b in zip(dp[w:hi + 1], dp[:hi + 1 - w])]
    return max(dp)


def dp_bitplane(ws, vs, W):
    tv = sum(vs)
    B = max(1, tv.bit_length())
    mask = (1 << (W + 1)) - 1
    P = [0] * B
    cumw = 0
    cumv = 0
    for w, v in zip(ws, vs):
        if w > W or v == 0:
            continue
        cumw += w
        cumv += v
        hi = W if cumw > W else cumw
        m = mask if hi == W else (1 << (hi + 1)) - 1
        Bc = max(1, cumv.bit_length())
        if Bc > B:
            Bc = B
        # candidate planes
        cand = [0] * B
        carry = 0
        vb = v.bit_length()
        for k in range(Bc):
            sk = (P[k] << w) & m
            if k < vb:
                vk = m if (v >> k) & 1 else 0
                cand[k] = sk ^ vk ^ carry
                carry = (sk & vk) | (carry & (sk ^ vk))
            elif carry:
                cand[k] = sk ^ carry
                carry = sk & carry
            else:
                cand[k] = sk
        valid = m ^ ((1 << w) - 1)
        # gt: cand > P
        gt = 0
        eq = valid
        for k in range(Bc - 1, -1, -1):
            ck = cand[k] & valid
            cand[k] = ck
            pk = P[k]
            gt |= eq & ck & ~pk
            eq &= ~(ck ^ pk)
            if not eq:
                # still need cand masked for lower planes
                for j in range(k - 1, -1, -1):
                    cand[j] &= valid
                break
        ngt = ~gt
        for k in range(Bc):
            P[k] = ((gt & cand[k]) | (ngt & P[k])) & m
    # prefix max by doubling
    s = 1
    while s <= W:
        gt = 0
        eq = mask
        S = [0] * B
        for k in range(B - 1, -1, -1):
            sk = (P[k] << s) & mask
            S[k] = sk
            gt |= eq & sk & ~P[k]
            eq &= ~(sk ^ P[k])
        ngt = ~gt
        for k in range(B):
            P[k] = ((gt & S[k]) | (ngt & P[k])) & mask
        s <<= 1
    ans = 0
    for k in range(B):
        if (P[k] >> W) & 1:
            ans |= 1 << k
    return ans


def dp_value(ws, vs, W, V, groups=None):
    # dp[x] = min weight achieving value x (capped at W+1 = unreachable).
    INF = W + 1
    dp = [INF] * (V + 1)
    dp[0] = 0
    # Group items by value. A group of value v with weights sorted ascending
    # has min weight P[k] for taking k of them (prefix sums, convex in k),
    # so the bounded transition newdp[x] = min_k dp[x-kv] + P[k] has a
    # monotone argmin and is done by divide and conquer.
    if groups is None:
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
            dp[v:hi + 1] = [a if a <= b + w else b + w
                            for a, b in zip(dp[v:hi + 1], dp[:hi + 1 - v])]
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


def pareto(ws, vs, W, budget=None):
    # Nondominated (weight, value) frontier, weights ascending, values
    # strictly increasing. Merge the frontier with its shift by each item.
    # With a budget (merge steps), return None once the projected total
    # work exceeds it, so the caller can fall back to a DP.
    pw = [0]
    pv = [0]
    steps = 0
    n = len(ws)
    for idx in range(n):
        w = ws[idx]
        v = vs[idx]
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
        if budget is not None:
            steps += 2 * m
            if steps + 2 * len(pw) * (n - idx - 1) > budget:
                return None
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


def bnb(ws, vs, W, node_budget=30000):
    n = len(ws)
    if n == 0:
        return 0
    # Ratio order, descending; ties: heavier value first.
    order = sorted(range(n), key=lambda i: (-(vs[i] / ws[i]), -vs[i]))
    w = [ws[i] for i in order]
    v = [vs[i] for i in order]
    # Prefix sums for the fractional bound.
    pw = [0] * (n + 1)
    pv = [0] * (n + 1)
    for i in range(n):
        pw[i + 1] = pw[i] + w[i]
        pv[i + 1] = pv[i] + v[i]

    def bound(idx, cap, val):
        # Fractional fill of items idx..n-1 into cap, added to val.
        # Find the last item that fits whole via prefix weights.
        target = pw[idx] + cap
        j = bisect_right(pw, target, idx + 1, n + 1) - 1
        b = val + (pv[j] - pv[idx])
        if j < n:
            rem = cap - (pw[j] - pw[idx])
            if rem > 0:
                b += rem * v[j] / w[j]
        return b

    # Greedy incumbent in ratio order, then 1-for-1 swap improvement.
    take = [False] * n
    cap = W
    best = 0
    for i in range(n):
        if w[i] <= cap:
            take[i] = True
            cap -= w[i]
            best += v[i]
    improved = True
    rounds = 0
    while improved and rounds < 3:
        improved = False
        rounds += 1
        for i in range(n):
            if take[i]:
                continue
            if w[i] <= cap:
                take[i] = True
                cap -= w[i]
                best += v[i]
                improved = True
                continue
            # Swap out the least-ratio taken item that frees enough room.
            for j in range(n - 1, -1, -1):
                if take[j] and v[i] > v[j] and w[i] - w[j] <= cap:
                    take[j] = False
                    take[i] = True
                    cap += w[j] - w[i]
                    best += v[i] - v[j]
                    improved = True
                    break

    nodes = 0
    # Iterative DFS: stack of (idx, cap, val). Try "take" branch first
    # (ratio order makes it the promising side).
    stack = [(0, W, 0)]
    while stack:
        idx, cap, val = stack.pop()
        if idx >= n:
            if val > best:
                best = val
            continue
        nodes += 1
        if nodes > node_budget:
            return None
        # Bound check: fractional fill cannot beat the incumbent.
        if bound(idx, cap, val) <= best:
            continue
        # Push skip branch, then take branch (processed first).
        stack.append((idx + 1, cap, val))
        if w[idx] <= cap:
            nv = val + v[idx]
            if nv > best:
                best = nv
            stack.append((idx + 1, cap - w[idx], nv))
    return best

def small_w_solve(items, W):
    # W is tiny and items are many: bucket values by weight, keep only the
    # top W//w values per weight (more copies can never fit), then run the
    # capacity DP on the reduced set. Avoids sorting every item.
    from heapq import nlargest
    buckets = {}
    for w, v in items:
        b = buckets.get(w)
        if b is None:
            buckets[w] = [v]
        else:
            b.append(v)
    ws = []
    vs = []
    for w, b in buckets.items():
        keep = W // w
        top = nlargest(keep, b) if len(b) > keep else b
        for v in top:
            ws.append(w)
            vs.append(v)
    if sum(ws) <= W:
        return sum(vs)
    return dp_capacity(ws, vs, W)


def solve_case(items, W):
    # items: list of (w, v) usable (w <= W, v > 0), unsorted.
    if not items:
        return 0
    if W <= 256 and len(items) > 3000:
        return small_w_solve(items, W)
    items = [(w, -v) for w, v in items]
    items.sort()
    # Keep only the top W//w values per weight: more copies can never fit.
    ws = []
    vs = []
    tw = 0
    tv = 0
    cells_cap = 0
    i = 0
    n0 = len(items)
    while i < n0:
        w = items[i][0]
        keep = W // w
        j = i
        while j < n0 and items[j][0] == w and keep:
            v = -items[j][1]
            ws.append(w)
            vs.append(v)
            tw += w
            tv += v
            cells_cap += W if tw > W else tw
            keep -= 1
            j += 1
        while j < n0 and items[j][0] == w:
            j += 1
        i = j
    if tw <= W:
        return tv
    n = len(ws)
    if n <= 20:
        return mitm(ws, vs, W)
    # Cost model in DP-cell units (calibrated against local benchmarks).
    cells_cap += n * 20
    groups = {}
    for w, v in zip(ws, vs):
        g = groups.get(v)
        if g is None:
            groups[v] = [w]
        else:
            g.append(w)
    cells_val = len(groups) * 20
    cumv = 0
    for v, grp in groups.items():
        cumv += v * len(grp)
        cells_val += (tv if cumv > tv else cumv) * (1 if len(grp) == 1 else 2)
    if n <= 34:
        cells_mitm = (1 << (n // 2)) * 10 + n * 15
    else:
        cells_mitm = None
    best = cells_cap
    method = 0
    if cells_val < best:
        best = cells_val
        method = 1
    if cells_mitm is not None and cells_mitm < best:
        best = cells_mitm
        method = 2
    # Branch-and-bound first when its fractional bound is likely to prune
    # hard: few items fit at once, or every DP estimate is expensive.
    # Skipped when the value DP is cheap (few distinct values), where B&B
    # only burns its budget. A blown budget falls through to the DP flow.
    if n <= 600 and cells_val >= 150000:
        fit_est = (W * n) // tw if tw else 0
        if fit_est <= 16 and (fit_est <= 6 or best >= 60000):
            budget = best // 40
            if budget < 1500:
                budget = 1500
            elif budget > 30000:
                budget = 30000
            ans = bnb(ws, vs, W, node_budget=budget)
            if ans is not None:
                return ans
    elif method == 1 and n <= 150:
        # Tiny integer values: the fractional bound's gap is under one
        # value unit, so B&B prunes almost everything when n is modest.
        # At n in the hundreds the branching wins instead, so cap n and
        # keep the budget small; a blown budget falls back to dp_value.
        fit_est = (W * n) // tw if tw else 0
        if fit_est <= 40:
            ans = bnb(ws, vs, W, node_budget=5000)
            if ans is not None:
                return ans
    if best > 4000000 and cells_mitm is None:
        # Outside the stated bounds; the frontier method stays exact.
        return pareto(ws, vs, W)
    if best >= 3000:
        ans = pareto(ws, vs, W, budget=int(best * 0.2) + 1500)
        if ans is not None:
            return ans
    if method == 0:
        return dp_bitplane(ws, vs, W) if W >= 500 else dp_capacity(ws, vs, W)
    if method == 1:
        return dp_value(ws, vs, W, tv, groups)
    return mitm(ws, vs, W)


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
        end = pos + 2 * n
        items = [(w, v) for w, v in zip(nums[pos:end:2], nums[pos + 1:end:2])
                 if w <= W and v]
        pos = end
        tw = sum(w for w, _ in items)
        if tw <= W:
            out.append(str(sum(v for _, v in items)))
        else:
            out.append(str(solve_case(items, W)))
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
