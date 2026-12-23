"""Figures for the notebook / README (matplotlib). Reads results/*.json."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
OUT = HERE / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BERRY, TEAL, GOLD, GREY, INK = "#8E2C48", "#2F7F8C", "#C98B2B", "#9A9A9A", "#2B2B2B"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False})


def load():
    R = json.load(open(HERE / "results" / "results.json"))
    B = json.load(open(HERE / "results" / "results_epydemix.json"))
    return R, B


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=200)
    return fig


def fig_data(e):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    per_month = e.groupby(e.day // 30).size()
    ax[0].plot(per_month.index * 30, per_month.values, c=BERRY)
    ax[0].axvspan(1000, 2000, color=GREY, alpha=.15, label="windows used (days 1000-2000)")
    ax[0].set(xlabel="day since start of the forum", ylabel="contacts per 30 days", title="Activity of the community")
    ax[0].legend()
    for col, lab, c in [("escort", "escorts (sellers)", BERRY), ("buyer", "sex buyers", TEAL)]:
        k = e.drop_duplicates(["escort", "buyer"])[col].value_counts().values
        v, n = np.unique(k, return_counts=True)
        ax[1].loglog(v, n / n.sum(), "o", ms=3, c=c, label=lab)
    ax[1].set(xlabel="number of distinct partners k", ylabel="P(k)", title="Heavy-tailed degree distribution")
    ax[1].legend()
    return _save(fig, "fig0_data")


def fig_replication(R):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    lab = {"None": ("empirical", BERRY, "-"), "RD": ("RD: time stamps shuffled", TEAL, "--"),
           "RT": ("RT: partners rewired", GOLD, "--"), "RDT": ("RDT: both shuffled", GREY, ":")}
    for k, (l, c, ls) in lab.items():
        ax[0].plot(R["E1_curves"][k], c=c, ls=ls, lw=2, label=l)
    ax[0].set(xlabel="days since the first infection", ylabel="fraction infected", title="SI, ρ = 1: real timing vs null models")
    ax[0].legend(fontsize=8)
    th = R["E1_threshold"]
    ax[1].semilogx(th["rho"], th["omega"], "o", c=BERRY)
    r = np.array(th["rho"]); m = r >= 0.3
    b, a = np.polyfit(r[m], np.array(th["omega"])[m], 1)
    xx = np.linspace(th["rho_star"], 1, 50); ax[1].plot(xx, a + b * xx, c=INK, lw=1)
    ax[1].axvline(th["rho_star"], c=BERRY, ls="--", lw=1)
    ax[1].axvline(th["meanfield"], c=TEAL, ls="--", lw=1)
    ax[1].text(th["rho_star"] * 1.05, 0.55, "temporal\nρ* = %.2f" % th["rho_star"], color=BERRY, fontsize=9)
    ax[1].text(th["meanfield"] * 1.05, 0.55, "static ⟨k⟩/⟨k²⟩\n= %.3f" % th["meanfield"], color=TEAL, fontsize=9)
    ax[1].set(xlabel="transmission probability per contact ρ", ylabel="outbreak size Ω (800 days)", title="Epidemic threshold")
    return _save(fig, "fig1_replication")


def fig_hsv(R):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    f = np.array(R["E2"]["f"])
    for key, ls, nm in [("orig", "-", "real timing"), ("RD", "--", "time shuffled")]:
        d = R["E2"][key]
        ax[0].plot(f, d["HSV_primary"], "o" + ls, c=BERRY, label=f"HSV (intermittent), {nm}")
        ax[0].plot(f, d["SI_rescaled"], "s" + ls, c=TEAL, label=f"continuous, ρ = f, {nm}")
    ax[0].set(xlabel="shedding fraction f (share of days infectious)", ylabel="outbreak size Ω",
              title="Same average infectiousness")
    ax[0].legend(fontsize=7)
    E3 = R["E3"]
    ax[1].plot(E3["episode"], E3["HSV_primary"], "o-", c=BERRY, label="HSV, starts with a primary episode")
    ax[1].plot(E3["episode"], E3["HSV_noprimary"], "o--", c=GOLD, label="HSV, starts at random (no primary)")
    ax[1].axhline(E3["SI_rescaled"], c=TEAL, ls=":", label="continuous, ρ = 0.3")
    ax[1].set_xscale("log"); ax[1].set_xticks(E3["episode"]); ax[1].set_xticklabels(E3["episode"])
    ax[1].set(xlabel="mean length of a shedding episode (days)", ylabel="outbreak size Ω", title="f = 0.3: timing of shedding")
    ax[1].legend(fontsize=7)
    return _save(fig, "fig2_hsv")


def fig_interventions(R):
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    E4 = R["E4"]; b = np.array(E4["budget"]) * 100
    sty = {"random": (GREY, "random"), "acquaintance": (GOLD, "acquaintance (partner of a random person)"),
           "past_degree": (TEAL, "most partners in the PREVIOUS year (data)"), "degree": (BERRY, "most partners (oracle)")}
    for k, (c, l) in sty.items():
        ax.plot(b, E4[k], "o-", c=c, label=l)
    ax.set(xlabel="% of people protected / treated", ylabel="outbreak size Ω", title="HSV (f = 0.3): who to target")
    ax.legend(fontsize=7)
    return _save(fig, "fig3_interventions")


def fig_epydemix(R, B):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(R["E1_curves"]["None"], c=BERRY, lw=2, label="real temporal network (SI, ρ = 1)")
    ax[0].plot(B["B1_K5_f1.0"], c=GOLD, lw=2, label="epydemix, 5 activity classes")
    ax[0].plot(B["B1_K1_f1.0"], c=TEAL, lw=2, label="epydemix, homogeneous mixing")
    ax[0].set(xlabel="days", ylabel="fraction ever infected", title="Network vs compartmental models")
    ax[0].legend(fontsize=8)
    cols = [GREY, TEAL, BERRY]
    for (k, v), c in zip(B["B2"].items(), cols):
        t = np.arange(len(v["median"])) / 365
        ax[1].plot(t, v["median"], c=c, lw=2, label=k)
        ax[1].fill_between(t, v["q05"], v["q95"], color=c, alpha=.15)
    ax[1].axvline(2, c=INK, lw=.8, ls=":")
    ax[1].set(xlabel="years", ylabel="fraction ever infected", title="epydemix: HSV interventions from year 2")
    ax[1].legend(fontsize=7)
    return _save(fig, "fig4_epydemix")
