"""
stisim.py - epidemic simulations on the temporal sexual contact network of
Rocha, Liljeros & Holme (PLoS Comput Biol 2011).

Data: Netzschleuder "escorts" (edges.csv: source = escort, target = sex buyer,
time = day since the start of the forum).

Models
------
SI   : susceptible -> infected forever; transmission prob. rho per contact.
SIR  : infected for delta days, then removed.
HSV  : S -> A <-> L. A = shedding (infectious), L = latent (not infectious).
       A episode length ~ geometric with mean `episode` days; the long-run
       fraction of days in A is `shed_frac`. Transmission prob. rho per contact
       only if the infected partner is in A on that day.

Protocol (as in the paper): 800-day windows starting at T0 = 1000 ... 1200;
the seed is the escort of the first contact of the window; contacts on the
same day are put in random order; outbreak size = infected / nodes in window.
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path(__file__).parent / "data"


def load_contacts():
    e = pd.read_csv(DATA / "edges.csv")
    e.columns = [c.strip("# ").strip() for c in e.columns]
    e = e.rename(columns={"source": "escort", "target": "buyer", "time": "day"})
    return e[["escort", "buyer", "day", "oral", "kiss", "anal"]].sort_values("day").reset_index(drop=True)


def window(e, t0, length=800):
    return e[(e.day >= t0) & (e.day < t0 + length)].reset_index(drop=True)


# ---------------------------------------------------------------- null models
def randomize(w, kind, rng):
    """RD: shuffle time stamps; RT: shuffle buyers (escort times kept); RDT: both."""
    w = w.copy()
    if kind in ("RD", "RDT"):
        w["day"] = rng.permutation(w["day"].values)
    if kind in ("RT", "RDT"):
        w["buyer"] = rng.permutation(w["buyer"].values)
    return w.sort_values("day", kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------- core engine
class _Shedding:
    """Lazy alternating renewal process A/L for one infected node."""
    __slots__ = ("switch", "state0")

    def __init__(self, t_inf, rng, p_end_A, p_start_A, horizon, start_in_A=True):
        # alternating A/L durations (geometric), generated in one vectorised batch.
        # start_in_A=True: the infection starts with a shedding episode (primary episode)
        self.state0 = start_in_A
        span = horizon - t_inf + 1
        cycle = 1 / p_end_A + 1 / p_start_A
        n = int(2 * span / cycle) + 8
        while True:
            dA = rng.geometric(p_end_A, n)
            dL = rng.geometric(p_start_A, n)
            d = np.empty(2 * n, dtype=np.int64)
            if start_in_A:
                d[0::2], d[1::2] = dA, dL
            else:
                d[0::2], d[1::2] = dL, dA
            sw = t_inf + np.cumsum(d)
            if sw[-1] > horizon:
                break
            n *= 2
        if not start_in_A:
            sw = np.concatenate([[t_inf], sw])   # virtual switch: in L from day t_inf
        self.switch = sw

    def shedding(self, day):
        # number of switches that already happened; even -> still in A
        return (np.searchsorted(self.switch, day, side="right") % 2) == 0


def simulate(w, rho, rng, model="SI", delta=None, shed_frac=0.15, episode=3.0,
             removed=None, return_curve=False, seed_node=None, primary=True):
    """Run one epidemic on the contact list w (already a window).

    removed : set of nodes that are immune/treated from the start (interventions)
    primary : HSV only. True = a new infection starts with a shedding episode
              (primary episode); False = it starts in A with prob. shed_frac only
    returns outbreak size (fraction of window nodes, removed nodes excluded from
    the numerator only) and optionally the cumulative curve per day.
    """
    # random order inside each day
    order = np.lexsort((rng.random(len(w)), w["day"].values))
    es = w["escort"].values[order]
    bs = w["buyer"].values[order]
    ds = w["day"].values[order]
    # node ids are unique across escorts and buyers in the dataset
    nodes = np.unique(np.concatenate([es, bs]))
    N = len(nodes)
    removed = removed or set()

    inf_day = {}
    shed = {}
    if seed_node is None:
        seed_node = es[0]
    if seed_node in removed:
        return (0.0, None) if return_curve else 0.0
    t_start = ds[0]
    inf_day[seed_node] = t_start
    horizon = ds[-1] + 1
    if model == "HSV":
        p_end_A = 1.0 / episode
        # stationary fraction f = p_start / (p_start + p_end)
        p_start_A = p_end_A * shed_frac / (1 - shed_frac)
        shed[seed_node] = _Shedding(t_start, rng, p_end_A, p_start_A, horizon, True)

    def infectious(node, day):
        t = inf_day.get(node)
        if t is None or t > day:
            return False
        if model == "SI":
            return True
        if model == "SIR":
            return day - t < delta
        return shed[node].shedding(day)

    draws = rng.random(len(es))
    for k in range(len(es)):
        a, b, day = es[k], bs[k], ds[k]
        ia, ib = infectious(a, day), infectious(b, day)
        if ia == ib:
            continue
        target = b if ia else a
        if target in inf_day or target in removed:
            continue
        if draws[k] < rho:
            inf_day[target] = day
            if model == "HSV":
                shed[target] = _Shedding(day, rng, p_end_A, p_start_A, horizon,
                                         primary or rng.random() < shed_frac)

    omega = len(inf_day) / N
    if not return_curve:
        return omega
    days = np.arange(t_start, horizon)
    t_inf = np.sort(np.fromiter(inf_day.values(), float))
    curve = np.searchsorted(t_inf, days, side="right") / N
    return omega, curve


# ---------------------------------------------------------------- helpers
T0S = np.arange(1000, 1201, 10)   # 21 sampling windows


def outbreak_size(e, rho, runs_per_window=5, null=None, rng=None, t0s=T0S, **kw):
    rng = rng or np.random.default_rng(1)
    out = []
    for t0 in t0s:
        w = window(e, t0)
        for _ in range(runs_per_window):
            ww = randomize(w, null, rng) if null else w
            out.append(simulate(ww, rho, rng, **kw))
    return np.array(out)


def mean_curve(e, rho, runs_per_window=5, null=None, rng=None, t0s=T0S, length=800, **kw):
    rng = rng or np.random.default_rng(2)
    curves = []
    for t0 in t0s:
        w = window(e, t0, length)
        for _ in range(runs_per_window):
            ww = randomize(w, null, rng) if null else w
            _, c = simulate(ww, rho, rng, return_curve=True, **kw)
            if c is None:
                c = np.zeros(length)
            c = np.pad(c, (0, max(0, length - len(c))), mode="edge")[:length]
            curves.append(c)
    return np.mean(curves, axis=0)


def threshold(rhos, omegas, fit_min=0.3):
    """Paper's method: linear fit of <Omega> vs rho for rho >= fit_min; crossing with 0."""
    rhos, omegas = np.asarray(rhos), np.asarray(omegas)
    m = rhos >= fit_min
    b, a = np.polyfit(rhos[m], omegas[m], 1)
    return -a / b
