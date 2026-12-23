# Timing matters: STI spreading on a real temporal sexual network, and what changes for HSV

Exam project for *Digital Epidemiology* (University of Trento, A.Y. 2025/26).

It replicates the main results of **Rocha, Liljeros & Holme (2011)**, *Simulated epidemics in an empirical spatiotemporal network of 50,185 sexual contacts*, PLoS Computational Biology 7(3): e1001109, and extends them to herpes simplex virus (HSV), whose infectiousness is intermittent.

## Contents
| File | What it is |
|---|---|
| `STI_temporal_network_HSV.ipynb` | Main notebook: data, replication, HSV extension, interventions, epydemix comparison, conclusions |
| `stisim.py` | Event-driven SI / SIR / HSV (S → A ↔ L) simulations on the time-ordered contact list, null models (RD, RT, RDT), threshold estimate |
| `experiments.py` | Runs all network experiments → `results/results.json` |
| `partb.py` | Compartmental models with [epydemix](https://github.com/epistorm/epydemix): homogeneous vs activity classes, intervention scenarios → `results/results_epydemix.json` |
| `figures.py` | Figures (`results/figures/`) |
| `data/` | Contact data (Netzschleuder "escorts" network, from the paper's Dataset S1) |

## Main results
- **Replication:** with the real timing 62% of people are infected after 800 days (SI, ρ = 1) vs 53% when time stamps are shuffled and 78% when partners are rewired; epidemic threshold ρ* ≈ 0.175 (paper: 0.19 ± 0.01) vs ⟨k⟩/⟨k²⟩ ≈ 0.047 on the static network.
- **HSV extension:** with the same average infectiousness, intermittent (HSV-like) infection spreads more than a continuous one when infection starts with a shedding (primary) episode: being infectious right after infection matters most on a bursty temporal network.
- **Interventions:** protecting 1% of people chosen from the previous year's data reduces the outbreak by 58%, 5% chosen by acquaintance by 84%, 10% at random by 33%.
- **Compartmental models:** a homogeneous model predicts 1.7% infected instead of 62%; activity classes recover the final size but not the speed.

## Run
```bash
pip install -r requirements.txt
python experiments.py      # ~5 min
python partb.py            # ~2 min
jupyter notebook STI_temporal_network_HSV.ipynb
```

## Limitations
Single specific population (commercial sex, Brazil, 2002–2008) reported by buyers only; post date used as encounter date; closed network; constant transmission probability; illustrative HSV parameters. Results describe mechanisms, not real-world prevalence.
