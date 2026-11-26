import sys, cProfile, pstats, random, time
import numpy as np
sys.argv = ["x", "env=insurer", f"N={sys.argv[1]}", "sh=32", "fair=1", "merge=1", "clocknode=1", "maxin=48"] + sys.argv[3:]
MODE = sys.argv_mode = None
sys.path.insert(0, "scripts")
import run_pi as rp
from gympn.policy_iteration import episode_components
mode = __import__("os").environ["MODE"]
env = rp.make_env()
comps = episode_components(rp.make_env)
if mode == "cf":
    env.reset()
    for k in ('_flat_meta', '_flat_width', 'metadata'):
        setattr(env.frozen_pn, k, getattr(env.pn, k, None))
    env.pn.sim_only = env.frozen_pn.sim_only = comps[0]
random.seed(5); np.random.seed(5)
obs = env.reset()
pl = rp.make_planner(env)
# advance to mid-day with the heuristic
for _ in range(int(__import__("os").environ.get("WARM", 150))):
    if not env.pn.pn_actions: break
    env.step(pl.base(env))
print("clock", env.pn.clock, "options", len(env.pn.pn_actions))
pr = cProfile.Profile(); t=time.time(); n=0; s0=pl.steps[0]
pr.enable()
while n < 12 and env.pn.pn_actions:
    a = pl.choose(env, tag=(1, n)); env.step(a); n += 1
pr.disable()
print(mode, "N", rp.N, "sec/decision", (time.time()-t)/n, "steps/decision", (pl.steps[0]-s0)/n)
pstats.Stats(pr).sort_stats("cumulative").print_stats(18)
