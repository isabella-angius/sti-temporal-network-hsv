"""Run all network experiments and save results/results.json (used by the notebook)."""
import json, time
import numpy as np
import stisim as S

e = S.load_contacts()
R = {}
t = time.time()
def log(*a): print(round(time.time() - t), *a, flush=True)

# E1a: temporal vs randomized (SI, rho = 1)
R["E1_curves"] = {str(k): S.mean_curve(e, 1.0, runs_per_window=5, null=k).tolist() for k in [None, "RD", "RT", "RDT"]}
log("E1 curves")
# E1b: epidemic threshold
rhos = [0.01, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
om = [float(S.outbreak_size(e, r, runs_per_window=5).mean()) for r in rhos]
R["E1_threshold"] = {"rho": rhos, "omega": om, "rho_star": float(S.threshold(rhos, om))}
# static mean-field threshold <k>/<k^2> on the 800-day windows (k = distinct partners)
mf = []
for t0 in S.T0S:
    w = S.window(e, t0).drop_duplicates(["escort", "buyer"])
    k = np.concatenate([w.escort.value_counts().values, w.buyer.value_counts().values])
    mf.append(k.mean() / (k ** 2).mean())
R["E1_threshold"]["meanfield"] = float(np.mean(mf))
log("E1 threshold", R["E1_threshold"]["rho_star"], R["E1_threshold"]["meanfield"])

# E2: intermittent (HSV) vs continuous with the same average infectiousness
fs = [0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
R["E2"] = {"f": fs}
for null in [None, "RD"]:
    key = "orig" if null is None else null
    R["E2"][key] = {
        "HSV_primary": [float(S.outbreak_size(e, 1.0, 5, null, model="HSV", shed_frac=f, episode=3).mean()) for f in fs],
        "HSV_noprimary": [float(S.outbreak_size(e, 1.0, 5, null, model="HSV", shed_frac=f, episode=3, primary=False).mean()) for f in fs],
        "SI_rescaled": [float(S.outbreak_size(e, f, 5, null).mean()) for f in fs],
    }
    log("E2", key)

# E3: length of shedding episodes (f = 0.3)
eps = [1, 3, 7, 14, 30]
R["E3"] = {"episode": eps,
           "HSV_primary": [float(S.outbreak_size(e, 1.0, 5, model="HSV", shed_frac=0.3, episode=x).mean()) for x in eps],
           "HSV_noprimary": [float(S.outbreak_size(e, 1.0, 5, model="HSV", shed_frac=0.3, episode=x, primary=False).mean()) for x in eps],
           "SI_rescaled": float(S.outbreak_size(e, 0.3, 5).mean())}
log("E3")

# E4: interventions with a fixed budget (HSV, f = 0.3, rho = 1)
def targets(e, w, strategy, frac, rng):
    nodes = np.unique(np.concatenate([w.escort.values, w.buyer.values]))
    m = int(round(frac * len(nodes)))
    if m == 0:
        return set()
    if strategy == "random":
        return set(rng.choice(nodes, m, replace=False))
    if strategy == "degree":          # oracle: partners inside the window
        d = w.drop_duplicates(["escort", "buyer"])
        deg = pd_concat_counts(d)
        return set(deg.index[:m])
    if strategy == "past_degree":     # realistic: partners in the year BEFORE the window
        t0 = w.day.min()
        past = e[(e.day >= t0 - 365) & (e.day < t0)].drop_duplicates(["escort", "buyer"])
        deg = pd_concat_counts(past)
        deg = deg[deg.index.isin(nodes)]
        return set(deg.index[:m])
    if strategy == "acquaintance":    # a random partner of a random person
        nb = {}
        for a, b in zip(w.escort.values, w.buyer.values):
            nb.setdefault(a, []).append(b); nb.setdefault(b, []).append(a)
        chosen = set()
        while len(chosen) < m:
            v = nodes[rng.integers(len(nodes))]
            chosen.add(nb[v][rng.integers(len(nb[v]))])
        return chosen

import pandas as pd
def pd_concat_counts(d):
    return pd.concat([d.escort.value_counts(), d.buyer.value_counts()]).sort_values(ascending=False)

budgets = [0.0, 0.01, 0.02, 0.05, 0.1]
strategies = ["random", "acquaintance", "past_degree", "degree"]
rng = np.random.default_rng(7)
R["E4"] = {"budget": budgets}
for st in strategies:
    vals = []
    for b in budgets:
        out = []
        for t0 in S.T0S:
            w = S.window(e, t0)
            for _ in range(5):
                rem = targets(e, w, st, b, rng)
                # seed: first contact's escort if not protected, else first unprotected escort
                seed = next((x for x in w.escort.values if x not in rem), None)
                out.append(S.simulate(w, 1.0, rng, model="HSV", shed_frac=0.3, episode=3, removed=rem, seed_node=seed))
        vals.append(float(np.mean(out)))
    R["E4"][st] = vals
    log("E4", st, vals)

json.dump(R, open("results/results.json", "w"))
log("saved")
