"""Gate 1 and 2 of paper/DIRECTED_CERTIFICATE.md: the influence order of a net.

For the transitions that are fireable at the marking (the fixpoint of
GymProblem.net_partition), t influences t' directly if
  flow:      t produces into an input place of t', or
  conflict:  t and t' consume from a common place (mutual).
The strongly connected classes of this relation are the units, and their quotient is a
DAG (the influence order). cone(c): c and its descendants (what a decision of c can
change); up(c): c and its ancestors (what can change c). The certificate of the paper
is the partition into weakly connected pieces (components); it is recovered when the
DAG has no edges between classes that contain a decision.

For every net: the components, the classes with a decision (action transition) and
those without (exogenous: arrivals), the order between them, and for every class with
a decision the share of the net's transitions in its cone, i.e. what a lookahead of
one of its decisions would have to simulate; the rest is replayed.

usage: python scripts/influence_order.py [nets=insurer:1,insurer_alloc:1,bpic15:1,pipeline:1,fanout:3]
"""
import sys
from pathlib import Path

SUITE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUITE / "envs"))

from gympn.simulator import GymProblem      # noqa: E402
from simpn.simulator import SimToken        # noqa: E402


def fireable(pn):
    """Transitions that can ever fire from the current marking (over-approximation)."""
    trans = list(pn.actions) + list(pn.events)
    markable = {p._id for p in pn.places if p.marking}
    live, changed = set(), True
    while changed:
        changed = False
        for t in trans:
            if t._id not in live and all(p._id in markable for p in t.incoming):
                live.add(t._id)
                markable.update(p._id for p in t.outgoing)
                changed = True
    return [t for t in trans if t._id in live]


def influence_order(pn):
    """classes (list of frozensets of transition ids, in a topological order),
    succ (class index -> set of class indices it directly influences),
    and the undirected components (list of frozensets)."""
    trans = fireable(pn)
    ids = [t._id for t in trans]
    ins = {t._id: {p._id for p in t.incoming} for t in trans}
    outs = {t._id: {p._id for p in t.outgoing} for t in trans}
    adj = {a: set() for a in ids}
    for a in ids:
        for b in ids:
            if a != b and (outs[a] & ins[b] or ins[a] & ins[b]):
                adj[a].add(b)
    # strongly connected classes (Tarjan, iterative)
    index, low, on, stack, comp_of, classes = {}, {}, set(), [], {}, []
    counter = [0]
    for root in ids:
        if root in index:
            continue
        work = [(root, iter(sorted(adj[root])))]
        index[root] = low[root] = counter[0]; counter[0] += 1
        stack.append(root); on.add(root)
        while work:
            v, it = work[-1]
            advanced = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter[0]; counter[0] += 1
                    stack.append(w); on.add(w)
                    work.append((w, iter(sorted(adj[w]))))
                    advanced = True
                    break
                if w in on:
                    low[v] = min(low[v], index[w])
            if advanced:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[v])
            if low[v] == index[v]:
                members = set()
                while True:
                    w = stack.pop(); on.discard(w); members.add(w)
                    if w == v:
                        break
                for w in members:
                    comp_of[w] = len(classes)
                classes.append(frozenset(members))
    succ = {i: set() for i in range(len(classes))}
    for a in ids:
        for b in adj[a]:
            if comp_of[a] != comp_of[b]:
                succ[comp_of[a]].add(comp_of[b])
    # undirected components
    und = {a: set(adj[a]) for a in ids}
    for a in ids:
        for b in adj[a]:
            und[b].add(a)
        for b in ids:               # a shared output place also joins two transitions in the paper's graph
            if a != b and outs[a] & outs[b]:
                und[a].add(b); und[b].add(a)
    seen, comps = set(), []
    for a in ids:
        if a in seen:
            continue
        todo, m = [a], set()
        while todo:
            x = todo.pop()
            if x in m:
                continue
            m.add(x); todo.extend(und[x] - m)
        seen |= m
        comps.append(frozenset(m))
    return classes, succ, comps


def closure(succ, i):
    out, todo = set(), [i]
    while todo:
        x = todo.pop()
        if x not in out:
            out.add(x); todo.extend(succ[x])
    return out


# ------------------------------------------------------------------ pipeline nets (structure only)
def _stage(ag, name, source, sink=None, skills=(0, 1)):
    """A stage with its own team: cases wait in `source`, an action assigns a case to a
    member of the team, and the completion returns the member and, if there is a next
    stage, hands the case over to `sink` (else it pays)."""
    team = ag.add_var(f"{name}_team", var_attributes=['skill'])
    for s in skills:
        team.put({'skill': s})
    busy = ag.add_var(f"{name}_busy", var_attributes=['case', 'skill'])
    ag.add_action([source, team], [busy], behavior=lambda c, r: [SimToken((c, r), delay=1)], name=f"{name}_start")
    if sink is None:
        ag.add_event([busy], [team], lambda b: [SimToken(b[1])], name=f"{name}_done", reward_function=lambda b: 1)
    else:
        ag.add_event([busy], [team, sink], lambda b: [SimToken(b[1]), SimToken(b[0])], name=f"{name}_done")


def make_pipeline(n=1, allow_postpone=False, stages=("intake", "triage", "handling", "payment")):
    """n parallel pipelines of hand-overs: intake -> triage -> handling -> payment."""
    ag = GymProblem(allow_postpone=allow_postpone)
    for i in range(n):
        arrival = ag.add_var(f"arrival_{i}", var_attributes=['id'])
        arrival.put({'id': 0})
        queues = [ag.add_var(f"{s}_queue_{i}", var_attributes=['id']) for s in stages]
        queues[0].put({'id': 0})
        ag.add_event([arrival], [arrival, queues[0]],
                     lambda a: [SimToken(a, delay=1), SimToken(a)], name=f"arrive_{i}")
        for k, s in enumerate(stages):
            _stage(ag, f"{s}_{i}", queues[k], queues[k + 1] if k + 1 < len(stages) else None)
    return ag


def make_fanout(n=3, allow_postpone=False):
    """One front office that routes every case to one of n back offices, each with its
    own team (the routing is the front office's decision)."""
    ag = GymProblem(allow_postpone=allow_postpone)
    arrival = ag.add_var("arrival", var_attributes=['id'])
    arrival.put({'id': 0})
    front = ag.add_var("front_queue", var_attributes=['id'])
    front.put({'id': 0})
    ag.add_event([arrival], [arrival, front], lambda a: [SimToken(a, delay=1), SimToken(a)], name="arrive")
    team = ag.add_var("front_team", var_attributes=['skill'])
    team.put({'skill': 0})
    for i in range(n):
        q = ag.add_var(f"back_queue_{i}", var_attributes=['id'])
        busy = ag.add_var(f"front_busy_{i}", var_attributes=['case', 'skill'])
        ag.add_action([front, team], [busy], behavior=lambda c, r: [SimToken((c, r), delay=1)], name=f"front_route_{i}")
        ag.add_event([busy], [team, q], lambda b: [SimToken(b[1]), SimToken(b[0])], name=f"front_done_{i}")
        _stage(ag, f"back_{i}", q)
    return ag


def build(name, n):
    if name == "pipeline":
        return make_pipeline(n)
    if name == "fanout":
        return make_fanout(n)
    from insurer_env import INSURER_BUILDERS
    from bpic15_env import BPIC15_BUILDERS
    return {**INSURER_BUILDERS, **BPIC15_BUILDERS}[name](n)


def report(name, n):
    pn = build(name, n)
    classes, succ, comps = influence_order(pn)
    actions = {t._id for t in pn.actions}
    total = sum(len(c) for c in classes)
    dec = [i for i, c in enumerate(classes) if c & actions]
    print(f"\n{name} (N={n}): {total} fireable transitions, {len(comps)} component(s) of the paper's certificate, "
          f"{len(classes)} classes, {len(dec)} with a decision, {len(classes) - len(dec)} exogenous")
    label = lambda i: "{" + ", ".join(sorted(classes[i])[:4]) + (", ..." if len(classes[i]) > 4 else "") + "}"
    comp_of = {t: k for k, m in enumerate(comps) for t in m}
    shares = []
    for i in dec:
        cone = closure(succ, i)
        size = sum(len(classes[j]) for j in cone)
        comp = comps[comp_of[next(iter(classes[i]))]]
        below = sorted(j for j in cone if j != i and j in dec)
        shares.append(size / len(comp))
        print(f"  class {label(i)}: cone = {size} of the {len(comp)} transitions of its component "
              f"({100 * size / len(comp):.0f}%)" + (f"; decisions downstream: {[label(j) for j in below]}" if below else ""))
    if shares:
        print(f"  mean share of the component that a lookahead simulates: {100 * sum(shares) / len(shares):.0f}% "
              f"(the paper's certificate: 100%)")
    return {"net": name, "N": n, "components": len(comps), "decision_classes": len(dec), "mean_cone_share": sum(shares) / max(1, len(shares))}


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    for item in opts.get("nets", "insurer:1,insurer_alloc:1,insurer_shared:1,bpic15:1,pipeline:1,fanout:3").split(","):
        nm, k = item.split(":")
        report(nm, int(k))
