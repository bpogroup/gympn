"""Gate, step 1 of the follow-up in paper/DIRECTED_CERTIFICATE.md: routing by load.

The case most likely to break the directed certificate: an upstream decision whose whole
point is the state of the classes below it. A front office routes every arriving case to
one of two back offices. In the class of policies of the directed certificate, the front
office reads the clock and its own marking (the type of the case to route) and NOT the
queues of the back offices; with full information it can balance the load.

Note what the restriction buys. The cone of the routing decision is the whole net either
way. The restriction is what keeps the cones of the BACK OFFICES small: if the router read
their queues, a decision of a back office would change later routing, hence the other
back office, and the three classes would merge into one.

The model (integer time, horizon L, solved exactly):
  arrivals: in every time unit a case arrives with probability ARR; its type is 0 with
      probability MIX, else 1;
  front office: routes the case to back office 0 or 1 at once;
  back office b: one handler, serves a waiting case of its own type first; a case in
      service completes in each time unit with probability C_MATCH if its type is b and
      C_MIS otherwise, and pays 1. The service is random, so that the router cannot infer
      the queues from what it sent.

Compared, all exactly:
  full    the optimal router with full information (dynamic program on the joint state);
  blind   the best router that reads (clock, type) only: from several starting rules, the
          joint action values averaged over the back-office states that occur with each
          (clock, type), then coordinate ascent over single entries until no flip
          improves. A local optimum of an exact objective: a LOWER bound on the best blind
          router, so the price is an UPPER bound;
  match   every case to the office of its type (the static rule);
  jsq     to the office with fewer cases, ties to the office of its type (full information).

usage: python scripts/blind_router_gate.py [L=10]
Output: a table and results/blind_router_gate.json.
"""
import itertools
import json
import sys
from pathlib import Path

SUITE = Path(__file__).resolve().parents[1]
opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
L = int(opts.get("L", 10))
sys.setrecursionlimit(1000000)


class Fanout:
    def __init__(self, c_match, c_mis, mix, arr):
        self.c = (c_match, c_mis)
        self.mix, self.arr = mix, arr
        self.types = [(arr * mix, 0), (arr * (1 - mix), 1)] + ([(1 - arr, None)] if arr < 1 else [])

    def start(self):
        return (0, 0, ((0, 0), None), ((0, 0), None))     # (t, type to route, office 0, office 1); office = (queue per type, type in service)

    def step(self, s, b):
        """[(probability, reward, next state)] after routing the case to office b."""
        t, typ, o0, o1 = s
        offs = [o0, o1]
        if typ is not None:
            q, sv = offs[b]
            offs[b] = ((q[0] + (typ == 0), q[1] + (typ == 1)), sv)
        outs = []
        for i, (q, sv) in enumerate(offs):
            if sv is None and (q[0] or q[1]):
                k = i if q[i] else 1 - i                    # its own type first
                q, sv = (q[0] - (k == 0), q[1] - (k == 1)), k
            if sv is None:
                outs.append([(1.0, 0.0, (q, None))])
            else:
                c = self.c[0] if sv == i else self.c[1]
                outs.append([(c, 1.0, (q, None)), (1 - c, 0.0, (q, sv))])
        res = []
        for p0, r0, n0 in outs[0]:
            for p1, r1, n1 in outs[1]:
                for pt, ty in self.types:
                    res.append((p0 * p1 * pt, r0 + r1, (t + 1, ty, n0, n1)))
        return res


def solve(m, router=None):
    """Value at the start and the value function: the optimum (router None) or the value
    of router(state) -> office."""
    V = {}

    def val(s):
        if s[0] >= L:
            return 0.0
        v = V.get(s)
        if v is not None:
            return v
        if s[1] is None:
            v = sum(p * (r + val(n)) for p, r, n in m.step(s, 0))
        elif router is None:
            v = max(sum(p * (r + val(n)) for p, r, n in m.step(s, b)) for b in (0, 1))
        else:
            v = sum(p * (r + val(n)) for p, r, n in m.step(s, router(s)))
        V[s] = v
        return v
    return val(m.start()), val, V


def occupancy(m, router):
    occ, layer = {}, {m.start(): 1.0}
    for _ in range(L):
        nxt = {}
        for s, w in layer.items():
            occ[s] = occ.get(s, 0.0) + w
            b = 0 if s[1] is None else router(s)
            for p, _, n in m.step(s, b):
                nxt[n] = nxt.get(n, 0.0) + w * p
        layer = nxt
    return occ


def best_blind(m):
    starts = {"match": lambda t, ty: ty, "office 0": lambda t, ty: 0, "alternate": lambda t, ty: t % 2,
              "match, then alternate type 0": lambda t, ty: ty if ty == 1 else t % 2}
    best_v, best_tab = -1.0, None
    for name, f in starts.items():
        tab = {(t, ty): f(t, ty) for t in range(L) for ty in (0, 1)}
        v = solve(m, lambda s: tab[s[0], s[1]])[0]
        for _ in range(20):             # improvement on the router's own state
            r = lambda s: tab[s[0], s[1]]
            _, val, _ = solve(m, r)
            agg = {}
            for s, w in occupancy(m, r).items():
                if s[1] is None:
                    continue
                d = agg.setdefault((s[0], s[1]), [0.0, 0.0])
                for b in (0, 1):
                    d[b] += w * sum(p * (rw + val(n)) for p, rw, n in m.step(s, b))
            new = dict(tab)
            new.update({k: int(d[1] > d[0]) for k, d in agg.items()})
            v2 = solve(m, lambda s: new[s[0], s[1]])[0]
            if v2 <= v + 1e-12:
                break
            tab, v = new, v2
        improved = True
        while improved:                 # coordinate ascent over single entries
            improved = False
            for k in sorted(tab):
                tab[k] ^= 1
                v2 = solve(m, lambda s: tab[s[0], s[1]])[0]
                if v2 > v + 1e-12:
                    v, improved = v2, True
                else:
                    tab[k] ^= 1
        if v > best_v:
            best_v, best_tab = v, dict(tab)
    return best_v, best_tab


def jsq(s):
    n = [sum(o[0]) + (o[1] is not None) for o in (s[2], s[3])]
    return s[1] if n[0] == n[1] else int(n[1] < n[0])


def main():
    # mismatch 'same': the offices are identical, so routing is pure load balancing
    grid = [(cm, cm if cx is None else cx, mix, arr)
            for cm, cx, mix, arr in itertools.product((0.4, 0.6, 0.9), (0.2, None), (0.5, 0.75), (1.0, 0.7))]
    if "only" in opts:
        grid = grid[:int(opts["only"])]
    rows = []
    print(f"horizon {L}; values are expected cases completed\n"
          f"{'match':>5} {'mis':>5} {'mix':>5} {'arr':>4} | {'full':>7} {'blind':>7} {'match':>7} {'jsq':>7} |"
          f" {'price':>7} {'match loses':>11}  states  blind rule sends type 0 / type 1 to office 1 (share of the clock)")
    for cm, cx, mix, arr in grid:
        m = Fanout(cm, cx, mix, arr)
        full, _, V = solve(m)
        vm = solve(m, lambda s: s[1])[0]
        vj = solve(m, jsq)[0]
        blind, tab = best_blind(m)
        sh = [sum(tab[t, ty] for t in range(L)) / L for ty in (0, 1)]
        rows.append({"c_match": cm, "c_mis": cx, "mix": mix, "arr": arr, "full": full, "blind": blind, "match": vm,
                     "jsq": vj, "price_rel": (full - blind) / full, "match_loss_rel": (full - vm) / full,
                     "states": len(V), "blind_to_office1": sh})
        print(f"{cm:>5} {cx:>5} {mix:>5} {arr:>4} | {full:7.3f} {blind:7.3f} {vm:7.3f} {vj:7.3f} | "
              f"{100 * (full - blind) / full:6.2f}% {100 * (full - vm) / full:10.2f}%  {len(V):>6}  {sh[0]:.1f} / {sh[1]:.1f}", flush=True)
    (SUITE / "results" / "blind_router_gate.json").write_text(json.dumps({"L": L, "rows": rows}, indent=1))
    w = max(rows, key=lambda r: r["price_rel"])
    mean = sum(r["price_rel"] for r in rows) / len(rows)
    print(f"\nprice of a blind router: mean {100 * mean:.2f}% of the optimum, largest {100 * w['price_rel']:.2f}% "
          f"(match {w['c_match']}, mismatch {w['c_mis']}, mix {w['mix']}, arrivals {w['arr']})")


if __name__ == "__main__":
    main()
