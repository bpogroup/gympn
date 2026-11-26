"""Gate 3 of paper/DIRECTED_CERTIFICATE.md: what does a downstream-blind upstream cost?

The directed certificate is exact for policies whose information flows downstream: the
policy of a class reads its own class and its ancestors. An upstream department then
cannot react to the queues of the departments after it. This script measures the price
on a two-stage hand-over that is small enough for exact dynamic programming, and that
is built so that downstream information is plausibly worth something.

The model (integer time, horizon L, one case arrives per time unit):
  stage 1 (one clerk): a waiting case has a risk, low or high. The clerk handles it fast
      (D_FAST time units; the case is bad with probability PB[risk]) or safely (D_SAFE
      time units; the case is good). Work-conserving: a free clerk must take a case.
      The decision is which risk to take and how to handle it.
  stage 2 (one handler; a case in service completes in each time unit with probability
      C2): handles the cases that stage 1 hands over and, with probability EXT per time
      unit, a case that arrives from elsewhere (a good one). A good case pays 1 at its
      completion. Stage 2 thus has randomness of its own, which stage 1 cannot infer
      from what it handed over. The handler does not see whether
      a case is bad, only how it was handled (fast-low, fast-high, safe). The decision
      is which kind to take next.
  waste=1: bad cases are handed over like good ones and waste the handler's time
      (errors are found downstream); then stage 1 should be careful when stage 2 is
      congested and fast when it is idle, which it can only do if it sees stage 2.
  waste=0: bad cases are stopped at stage 1.

Compared, all exactly:
  full    the optimum when both stages see everything (dynamic program on the joint state);
  blind   the best policy found in the class of the directed certificate: stage 1 reads
          the clock and its own stage, stage 2 reads everything. Found by alternating a
          best response of stage 2 (exact, dynamic program) with an improvement of stage 1
          on its own state (the joint action values averaged over the states of stage 2
          that occur with it), from several starting policies; the value reported is the
          exact value of the best pair found, so it is a LOWER bound on the best blind
          policy and the gap an UPPER bound on the price;
  alone   stage 1 maximizes its own output of good cases and ignores stage 2 entirely
          (the policy an independent department would learn), stage 2 best response;
  fast / safe   stage 1 always fast / always safe (low risk first), stage 2 best response.

usage: python scripts/blind_upstream_gate.py [L=12]
Output: a table and results/blind_upstream_gate.json.
"""
import itertools
import json
import sys
from pathlib import Path

SUITE = Path(__file__).resolve().parents[1]
opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
L = int(opts.get("L", 12))
SAFE = 2                                # the kind "handled safely" at stage 2


class Tandem:
    def __init__(self, pb, d_fast, d_safe, c2, waste, ext=0.0):
        self.pb, self.d_fast, self.d_safe, self.c2, self.waste, self.ext = pb, d_fast, d_safe, c2, waste, ext
        self.belief = (pb[0], pb[1], 0.0) if waste else (0.0, 0.0, 0.0)

    # state: (t, q1, s1, q2, s2); q1 = waiting per risk, s1 = None or (remaining, kind handed over),
    # q2 = waiting per kind (fast-low, fast-high, safe), s2 = None or the kind in service
    def start(self):
        return (0, (1, 1), None, (0, 0, 0), None)

    @staticmethod
    def x1(s):
        return s[0], s[1], s[2]

    def acts1(self, s):
        _, q1, s1, _, _ = s
        if s1 is not None or not any(q1):
            return [None]
        return [(r, a) for r in (0, 1) if q1[r] for a in (0, 1)]        # a = 0 fast, 1 safe

    def acts2(self, s):
        _, _, _, q2, s2 = s
        if s2 is not None or not any(q2):
            return [None]
        return [k for k in (0, 1, 2) if q2[k]]

    def step(self, s, a1, a2):
        """[(probability, reward, next state)] of the joint decision (a1, a2) at s."""
        t, q1, s1, q2, s2 = s
        if a1 is not None:
            r, a = a1
            q1 = (q1[0] - (r == 0), q1[1] - (r == 1))
            s1 = (self.d_safe, SAFE) if a else (self.d_fast, r)
        if a2 is not None:
            q2 = tuple(q2[k] - (k == a2) for k in range(3))
            s2 = a2
        t += 1
        rew = 0.0
        hand = [(1.0, None)]            # what stage 1 hands over at t
        if s1 is not None:
            s1 = (s1[0] - 1, s1[1])
            if s1[0] == 0:
                k = s1[1]
                if self.waste or k == SAFE:
                    hand = [(1.0, k)]
                else:                   # bad cases stop here: a good one goes on as a sure case
                    hand = [(1 - self.pb[k], SAFE), (self.pb[k], None)]
                s1 = None
        done = [(1.0, 0.0, None)] if s2 is None else [(self.c2, 1.0 - self.belief[s2], None), (1 - self.c2, 0.0, s2)]
        ext = [(1.0, 0)] if not self.ext else [(self.ext, 1), (1 - self.ext, 0)]
        out = []
        for ph, k in hand:
            q2n = q2 if k is None else tuple(q2[j] + (j == k) for j in range(3))
            for pd, rew, s2n in done:
                for pe, e in ext:
                    q2e = (q2n[0], q2n[1], q2n[2] + e)
                    for pr, r in ((.5, 0), (.5, 1)):
                        out.append((ph * pd * pe * pr, rew, (t, (q1[0] + (r == 0), q1[1] + (r == 1)), s1, q2e, s2n)))
        return out


def solve(m, pi1=None):
    """Values of the joint optimum (pi1 None) or of the best response of stage 2 to the
    stage-1 policy pi1 (a function of the state of stage 1). Returns (value at the
    start, value table, the decisions taken)."""
    V, P = {}, {}
    sys.setrecursionlimit(1000000)

    def val(s):
        if s[0] >= L:
            return 0.0
        v = V.get(s)
        if v is not None:
            return v
        a1s = m.acts1(s) if pi1 is None else [pi1(m.x1(s), m.acts1(s))]
        best, arg = -1.0, None
        for a1 in a1s:
            for a2 in m.acts2(s):
                q = sum(p * (r + val(n)) for p, r, n in m.step(s, a1, a2))
                if q > best + 1e-12:
                    best, arg = q, (a1, a2)
        V[s], P[s] = best, arg
        return best
    return val(m.start()), V, P, val


def occupancy(m, P):
    """Probability of every state under the decisions P, layer by layer."""
    occ = {m.start(): 1.0}
    layer = dict(occ)
    for _ in range(L):
        nxt = {}
        for s, w in layer.items():
            if s[0] >= L:
                continue
            a1, a2 = P[s]
            for p, _, n in m.step(s, a1, a2):
                nxt[n] = nxt.get(n, 0.0) + w * p
        occ.update(nxt)
        layer = nxt
    return occ


def improve(m, P, val):
    """Stage 1's best decision per state of ITS OWN stage, against stage 2's response:
    the joint action values averaged over the states of stage 2 that occur with it."""
    occ = occupancy(m, P)
    agg = {}
    for s, w in occ.items():
        if s[0] >= L:
            continue
        acts = m.acts1(s)
        if acts == [None]:
            continue
        d = agg.setdefault(m.x1(s), {})
        for a1 in acts:
            q = max(sum(p * (r + val(n)) for p, r, n in m.step(s, a1, a2)) for a2 in m.acts2(s))
            d[a1] = d.get(a1, 0.0) + w * q
    table = {x: max(d, key=d.get) for x, d in agg.items()}
    return table


def as_policy(table, default):
    return lambda x, acts: table[x] if x in table and table[x] in acts else default(x, acts)


def rule(prefer_safe):
    def pol(x, acts):
        if acts == [None]:
            return None
        return min(acts, key=lambda ra: (ra[1] != prefer_safe, ra[0]))     # low risk first
    return pol


def alone_policy(m):
    """Stage 1 maximizing its own expected output of good cases by the horizon."""
    V = {}

    def val(x):
        t, q1, s1 = x
        if t >= L:
            return 0.0
        if x in V:
            return V[x][0]
        acts = [None] if (s1 is not None or not any(q1)) else [(r, a) for r in (0, 1) if q1[r] for a in (0, 1)]
        best, arg = -1.0, None
        for a1 in acts:
            q, s = q1, s1
            if a1 is not None:
                r, a = a1
                q = (q[0] - (r == 0), q[1] - (r == 1))
                s = (m.d_safe, 1.0) if a else (m.d_fast, 1 - m.pb[r])
            rew = 0.0
            if s is not None:
                s = (s[0] - 1, s[1])
                if s[0] == 0:
                    rew, s = s[1], None
            v = rew + sum(.5 * val((t + 1, (q[0] + (r2 == 0), q[1] + (r2 == 1)), s)) for r2 in (0, 1))
            if v > best + 1e-12:
                best, arg = v, a1
        V[x] = (best, arg)
        return best
    val((0, (1, 1), None))

    def pol(x, acts):
        if acts == [None]:
            return None
        t, q1, s1 = x
        key = (t, q1, None if s1 is None else (s1[0], 1.0 if s1[1] == SAFE else 1 - m.pb[s1[1]]))
        if key not in V:
            val(key)
        a = V[key][1]
        return a if a in acts else acts[0]
    return pol


def best_blind(m, full_P, full_val, starts):
    """Alternate stage 2's best response and stage 1's improvement on its own state."""
    best = (-1.0, None)
    for name, pi1 in starts.items():
        seen = set()
        for it in range(30):
            v, V, P, val = solve(m, pi1)
            if v > best[0] + 1e-12:
                best = (v, f"{name}, iteration {it}")
            table = improve(m, P, val)
            sig = hash(frozenset(table.items()))
            if sig in seen:
                break
            seen.add(sig)
            pi1 = as_policy(table, rule(False))
    # the joint optimum, projected on stage 1's own state, as one more start
    table = improve(m, full_P, full_val)
    v, _, _, _ = solve(m, as_policy(table, rule(False)))
    if v > best[0] + 1e-12:
        best = (v, "projection of the joint optimum")
    return best


def main():
    rows = []
    grid = list(itertools.product((1, 0), (0.5, 0.8), ((0.1, 0.6), (0.3, 0.9)), (2, 3), (0.0, 0.3)))
    if "only" in opts:
        grid = grid[:int(opts["only"])]
    print(f"horizon {L}; values are expected good cases completed\n"
          f"{'waste':>5} {'C2':>3} {'p bad':>10} {'safe':>4} {'ext':>3} | {'full':>7} {'blind':>7} {'alone':>7} {'fast':>7} {'safe':>7} |"
          f" {'price':>7} {'of gain':>8}  states")
    for waste, c2, pb, d_safe, ext in grid:
        m = Tandem(pb, 1, d_safe, c2, waste, ext)
        full, V, P, val = solve(m)
        al = alone_policy(m)
        base = {"alone": al, "fast": rule(False), "safe": rule(True)}
        vals = {k: solve(m, p)[0] for k, p in base.items()}
        blind, how = best_blind(m, P, val, base)
        ref = max(vals["fast"], vals["safe"])               # the better of the two fixed rules
        price = full - blind
        row = {"waste": waste, "c2": c2, "pb": pb, "d_safe": d_safe, "ext": ext, "full": full, "blind": blind, "blind_from": how,
               **vals, "price": price, "price_rel": price / full,
               "price_of_gain": price / (full - ref) if full - ref > 1e-9 else 0.0, "states": len(V)}
        rows.append(row)
        print(f"{waste:>5} {c2:>3} {str(pb):>10} {d_safe:>4} {ext:>3} | {full:7.3f} {blind:7.3f} {vals['alone']:7.3f} "
              f"{vals['fast']:7.3f} {vals['safe']:7.3f} | {100 * price / full:6.2f}% {100 * row['price_of_gain']:7.1f}%  {len(V)}",
              flush=True)
    (SUITE / "results" / "blind_upstream_gate.json").write_text(json.dumps({"L": L, "rows": rows}, indent=1))
    worst = max(rows, key=lambda r: r["price_rel"])
    print(f"\nlargest price of a downstream-blind stage 1: {100 * worst['price_rel']:.2f}% of the optimum "
          f"({100 * worst['price_of_gain']:.0f}% of the gain of the optimum over the better fixed rule), at waste {worst['waste']}, C2 {worst['c2']}, p bad {worst['pb']}, safe {worst['d_safe']}, ext {worst['ext']}")


if __name__ == "__main__":
    main()
