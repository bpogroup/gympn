"""Pipeline: a hand-over chain of three stages, each with its own team (experiment of
paper/DIRECTED_CERTIFICATE.md, build step 1).

Cases arrive one per time unit with a type (0 or 1). A case goes through intake, triage and
handling in turn; each stage has a team of two members with codes 0 and 1. A member serves a
case of its own type (code == type) in BASE[s] + U{0,1} time units, and a case of the other
type in BASE[s] + 1 + U{0,1}. A completion at stage s hands the case over to stage s + 1; a
completion at the last stage pays 1 (a finished case).

Decisions: at every stage, which waiting case goes to which free member. The processes are
hand-overs, so ALL stages are one component of the paper's certificate (undirected graph:
the queues join them), while the directed certificate gives four classes ordered
intake -> triage -> handling (scripts/influence_order.py).

Heuristic: the downstream-first rule of the other environments. Among the enabled
assignments, the one at the most downstream stage with a waiting case, matched member
first. It is the anchor: random and heuristic normalize the returns (heldout.py).
"""
import random

from simpn.simulator import SimToken
from gympn.simulator import GymProblem

STAGES = ("intake", "triage", "handling")
BASE = (2, 2, 3)                          # base service time per stage
HORIZON = 20


def _serve(s):
    def behavior(c, r):
        t = c['type']
        extra = 0 if t == r['code'] else 1
        return [SimToken((c, r), delay=BASE[s] + extra + random.randint(0, 1))]
    return behavior


def _handover(b):
    return [SimToken(b[1]), SimToken(b[0])]         # the member is back, the case moves on


def _done(s):
    def behavior(b):
        return [SimToken(b[1])]                     # the member is back
    return behavior


def _arrive(a):
    return [SimToken({'type': random.randint(0, 1)}, delay=1),
            SimToken({'type': random.randint(0, 1)})]


def make_pipeline(regions=1, allow_postpone=False):
    """`regions` identical pipelines; with one region the net is the one above."""
    ag = GymProblem(allow_postpone=allow_postpone)
    for i in range(regions):
        tag = str(i)
        arrival = ag.add_var(f"arrival_{tag}", var_attributes=['type'])
        arrival.put({'type': 0})
        queues = [ag.add_var(f"{STAGES[s]}_queue_{tag}", var_attributes=['type']) for s in range(3)]
        queues[0].put({'type': 0})
        queues[0].put({'type': 1})
        ag.add_event([arrival], [arrival, queues[0]], _arrive, name=f"arrive_{tag}")
        for s, name in enumerate(STAGES):
            team = ag.add_var(f"{name}_team_{tag}", var_attributes=['code'])
            team.put({'code': 0})
            team.put({'code': 1})
            busy = ag.add_var(f"{name}_busy_{tag}", var_attributes=['type', 'code'])
            ag.add_action([queues[s], team], [busy], behavior=_serve(s), name=f"{name}_start_{tag}")
            if s < 2:
                ag.add_event([busy], [team, queues[s + 1]], _handover, name=f"{name}_done_{tag}")
            else:
                ag.add_event([busy], [team], _done(s), name=f"{name}_done_{tag}",
                             reward_function=lambda b: 1)
    return ag


def _rate(b):
    """Downstream first, then the matched member: higher is preferred."""
    tr = b[2]._id                                   # e.g. handling_start_0
    stage = STAGES.index(tr.split("_")[0])
    vals = [tok.value for _, tok in b[0]]
    case = next(v for v in vals if 'type' in v and 'code' not in v)
    member = next(v for v in vals if 'code' in v)
    return 10 * stage + (1 if case['type'] == member['code'] else 0)


def pipeline_heuristic(observable_net, tokens_comb, bindings=None):
    if not bindings:
        return None
    real = [b for b in bindings if isinstance(b, tuple) and b and isinstance(b[0], list)]
    if not real:
        return bindings[0]
    return max(real, key=_rate)


PIPELINE_BUILDERS = {
    "pipeline": lambda n=1, allow_postpone=False: make_pipeline(n, allow_postpone=allow_postpone),
}
PIPELINE_HEURISTICS = {name: pipeline_heuristic for name in PIPELINE_BUILDERS}
