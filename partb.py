"""Part B: the same models as compartmental (mean-field) models in epydemix.

Population = the 10,210 people active in the window 1000-1800 days.
Activity classes = quintiles of number of contacts; contact matrix C_ij =
contacts per day of a person in class i with people in class j (from the data).
K = 1 gives the homogeneous-mixing model.
"""
import json
import numpy as np, pandas as pd
import stisim as S
from epydemix import EpiModel
from epydemix.population import Population

e = S.load_contacts(); w = S.window(e, 1000); T = 800
cnt = pd.concat([w.escort, w.buyer]).value_counts(); N = len(cnt)

def population(K):
    cls = pd.Series(0, index=cnt.index) if K == 1 else pd.qcut(cnt.rank(method="first"), K, labels=False)
    Nk = cls.value_counts().sort_index().values
    M = np.zeros((K, K))
    for a, b in zip(cls[w.escort].values, cls[w.buyer].values):
        M[a, b] += 1; M[b, a] += 1
    C = M / (Nk[:, None] * T)
    pop = Population("escorts_K%d" % K); pop.add_population(Nk); pop.add_contact_matrix(C)
    return pop, Nk, C

def model(pop, rho, f, episode=3.0):
    g = 1 / episode
    if f >= 1:
        m = EpiModel(name="SI", compartments=["S", "A", "L"], parameters={"beta": rho})
        m.add_transition("S", "A", params=("beta", "A"), kind="mediated")
    else:
        m = EpiModel(name="HSV", compartments=["S", "A", "L"],
                     parameters={"beta": rho, "gamma": g, "r": g * f / (1 - f)})
        m.add_transition("S", "A", params=("beta", "A"), kind="mediated")
        m.add_transition("A", "L", params="gamma", kind="spontaneous")
        m.add_transition("L", "A", params="r", kind="spontaneous")
    m.set_population(pop)
    return m

def ic(Nk):
    K = len(Nk); seed = np.eye(K)[K - 1]          # one infected in the most active class
    return {"S": Nk - seed, "A": seed, "L": np.zeros(K)}

def end_date(days):
    return str((pd.Timestamp("2020-01-01") + pd.Timedelta(days=days - 1)).date())

def ever_infected(res):
    st = res.get_stacked_compartments()
    return 1 - st["S_total"] / N          # (Nsim, days)

if __name__ == "__main__":
    R = {}
    # B1: homogeneous vs activity-structured mean field, 800 days, rho = 1
    for K in [1, 5]:
        pop, Nk, C = population(K)
        for f in [1.0, 0.3]:
            res = model(pop, 1.0, f).run_simulations(start_date="2020-01-01", end_date=end_date(T), Nsim=50,
                                                     initial_conditions_dict=ic(Nk))
            R["B1_K%d_f%.1f" % (K, f)] = ever_infected(res).mean(axis=0).tolist()
        R["C_K%d" % K] = C.tolist(); R["Nk_K%d" % K] = Nk.tolist()
        print("B1", K, flush=True)
    # B2: intervention scenarios over 10 years, K = 5, HSV f = 0.3, rho = 1
    pop, Nk, C = population(5); D = 3650
    scen = {}
    base = model(pop, 1.0, 0.3)
    scen["baseline"] = base
    m = model(pop, 1.0, 0.3)              # condom use from year 2: per-contact transmission halved
    m.override_parameter(start_date=end_date(731), end_date=end_date(D), parameter_name="beta", value=0.5)
    scen["condoms (-50% per contact) from year 2"] = m
    m = model(pop, 1.0, 0.3)              # suppressive therapy from year 2: shedding 30% -> 10% of days
    m.override_parameter(start_date=end_date(731), end_date=end_date(D), parameter_name="r", value=(1 / 3) * 0.1 / 0.9)
    scen["suppressive therapy (shedding 30% -> 10%) from year 2"] = m
    R["B2"] = {}
    for k, m in scen.items():
        res = m.run_simulations(start_date="2020-01-01", end_date=end_date(D), Nsim=50, initial_conditions_dict=ic(Nk))
        x = ever_infected(res)
        R["B2"][k] = {"median": np.median(x, axis=0).tolist(), "q05": np.quantile(x, 0.05, axis=0).tolist(),
                      "q95": np.quantile(x, 0.95, axis=0).tolist()}
        print("B2", k, R["B2"][k]["median"][-1], flush=True)
    json.dump(R, open("results/results_epydemix.json", "w"))
