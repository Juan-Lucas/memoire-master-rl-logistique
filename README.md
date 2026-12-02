# Benchmarking Reinforcement Learning for Open Pit Mine Truck Dispatching: Productivity, Fuel Efficiency and Robustness

**Jean-Luc Mupasa Kalunga** (Faculty of Computer Science, Université Don Bosco de Lubumbashi, DR Congo) and **Olfa Ferchichi** (RIADI Laboratory, ENSI, University of Manouba, Tunisia)

Code and data of the article of the same title, under revision. The work started as a Master's thesis in Data Science (UDBL, 2025–2026), *Au-delà des heuristiques statiques : conception et mise en œuvre d'un agent d'apprentissage par renforcement pour l'optimisation holistique et dynamique de la logistique minière*.

---

## Overview

This simulation-based comparative study asks whether reinforcement learning offers measurable benefits over strong dispatching heuristics in a synthetic open pit mine. No new algorithm is proposed: the contribution is a controlled comparison protocol.

- **Ten policies** in the same stochastic discrete-event simulator (Gymnasium interface): six heuristics (FIFO, Fixed Assignment, Nearest Shovel, Shortest Path, Minimum Truck Waiting Time (MTWT), Static LP), two tabular agents (Q-Learning, SARSA) and two deep agents (DQN, PPO).
- **Formulation**: a partially observable semi-Markov decision process solved on a 23-component observation, with discounting per simulated minute.
- **Three main regimes**: nominal (12 trucks), high load (18 trucks) and frequent truck breakdowns (10% per cycle), with 3 shovels and 2 dumps.
- **Protocol**: five independent training seeds per agent and regime, 30 paired evaluation replications per regime, comparisons fixed before the campaign, Friedman, Wilcoxon with Holm correction, paired and hierarchical bootstrap.

## Main results

Single evaluation of the final campaign, seeds 42 to 71 (mean over 30 replications; for an agent, mean of its 5 models).

| Policy | Nominal (t/h) | High load (t/h) | Frequent breakdowns (t/h) | Fuel, nominal (L/t) |
|---|---|---|---|---|
| MTWT | **4,437** | **6,365** | **4,184** | 0.244 |
| PPO | 4,415 | 6,310 | 4,164 | 0.237 |
| Static LP | 4,404 | 6,351 | 4,150 | **0.235** |
| FIFO | 4,244 | 6,224 | 4,001 | 0.268 |
| Fixed Assignment | 4,246 | 6,205 | 3,999 | 0.270 |
| Q-Learning | 4,088 | 5,788 | 3,840 | 0.271 |
| Shortest Path | 4,026 | 4,658 | 3,858 | 0.239 |
| Nearest Shovel | 3,893 | 4,023 | 3,754 | **0.235** |
| SARSA | 3,573 | 5,410 | 3,353 | 0.304 |
| DQN | 1,287 | 985 | 1,579 | 0.565 |

- **No agent outperforms MTWT**, the most productive policy in all three main regimes. PPO is 0.5 to 0.9% below it and uses 1.4 to 2.8% less fuel per tonne than MTWT.
- **A fuel-aware variant of MTWT** matches the fuel efficiency of PPO in two of the three regimes, with a higher productivity.
- **Transfer**: PPO trained under nominal conditions loses at most 0.8% of productivity relative to regime-specific training under moderate disruptions, but falls 3 to 19% below MTWT near shovel saturation.
- **The evaluated DQN configuration** collapses onto voluntary waiting in most of its models; the tabular agents degrade as exploration decreases.
- The results are conditional on a synthetic mine model that is **not calibrated against site-specific operational data**.

## Additional evaluations

Run after the campaign, without retraining, on new seeds 72 to 101 (each evaluated once) unless stated otherwise. Results in `data/results_v2/extensions/`.

| Analysis | Folder | Module |
|---|---|---|
| Sensitivity to the simulator parameters | `sensibilite/` | `experiments.sensitivity` |
| Shovel outage, fleets near saturation | `perturbations/` | `experiments.disruptions` |
| Dump outage and road closure | `perturbations_verse_piste/` | `experiments.disruptions` |
| MTWT weighing fuel | `energie/` | `experiments.energy` |
| Breakdowns per operating time | `pannes_temps/` | `experiments.breakdown_model` |
| Predicted waiting without future information | `prevision_estimee/` | `experiments.forecast_info` |
| Agreement of PPO with MTWT, input saturation, WAIT runs, decision latency (selection seeds) | `diagnostics_politiques/` | `analysis.policy_diagnostics` |
| Value gap between WAIT and the best assignment in DQN (selection seeds) | `dqn_diagnostic/` | `analysis.dqn_diagnostic` |
| Hierarchical bootstrap, paired effect sizes, policy × regime interaction (campaign data) | `inference/` | `analysis.model_inference` |
| Equivalence test of the transfer (TOST, campaign data) | `transfert_tost/` | `analysis.transfer` |

The diagnostic retraining (PPO and DQN variants, reference interval of the discounting) uses `experiments.retraining`, and the default action of the tabular agents `experiments.tabular_fallback`; their results are available on request, like the trained models.

---

## Reproducing the results

**Environment** (Python 3.11.11, exact versions in `requirements.txt`; Gymnasium 1.2.3, Stable-Baselines3 2.8.0, PyTorch 2.5.1, CPU only):

```bash
conda create -n rl-test python=3.11.11
conda activate rl-test
pip install -r requirements.txt
pip install -e .
pytest                      # test suite
```

All parameters (regimes, seeds, hyperparameters, reward weights) are read from `configs/*.yaml` and archived with each set of results.

**Seeds.** Three disjoint sets: selection 20,000 to 20,009 (tuning and model choices), training 1 to 5, evaluation 42 to 71; the additional evaluations use 72 to 101.

**Campaign** (`experiments/campaign.py`; about 5 days of computation on a 4-core, 8-thread CPU):

```bash
python -m memoire_master_rl_logistique.experiments.campaign train     DIR --workers 4  # 90 training runs
python -m memoire_master_rl_logistique.experiments.campaign evaluate  DIR --workers 4  # single evaluation
python -m memoire_master_rl_logistique.experiments.campaign analyze   DIR              # tests, aggregation, transfer, ablation
python -m memoire_master_rl_logistique.experiments.campaign behaviour DIR --workers 4  # allocation among shovels (verified replay)
python -m memoire_master_rl_logistique.experiments.campaign rehearse  EMPTY_DIR        # small-scale rehearsal (~30 min)
```

`train` resumes where it stopped; `evaluate` refuses to start if a model is missing. The agent tuning trials are rerun with `experiments.agent_trials`. The trained models are kept out of git.

**Additional evaluations** (same pattern for each module of the table above):

```bash
python -m memoire_master_rl_logistique.experiments.forecast_info run DIR --models data/results_v2/campagne --workers 4
python -m memoire_master_rl_logistique.experiments.forecast_info analyze DIR
```

A run refuses to overwrite existing results: each set of seeds is evaluated once.

**Result figures** (`--lang en` for English labels):

```bash
python -m memoire_master_rl_logistique.plots.benchmark_comparisons CSV OUT_DIR
python -m memoire_master_rl_logistique.plots.robustness            CSV OUT_DIR
python -m memoire_master_rl_logistique.plots.campaign_curves       DIR/analyses/courbes_productivity_tph.csv OUT_DIR
python -m memoire_master_rl_logistique.plots.behaviour             DIR/analyses/comportement/behaviour_summary.csv OUT_DIR
```

The diagrams of Figures 1 to 5 (framework, software architecture, decision process, cycle chronology, regimes) are in `reports/article/v3/en/figures/` (English) and `reports/article/v3/figures/` (French).

---

## Repository structure

```
memoire_master_rl_logistique/
  env/          Gymnasium environment (MineEnv, 23-component state, predicted waiting)
  simulation/   event engine, road network, fuel, reward, simulator variants
  rl/           PPO, DQN, Q-Learning, SARSA training (discounting per minute)
  baselines/    FIFO, Fixed Assignment, Nearest Shovel, Shortest Path, MTWT, Static LP
  experiments/  regimes, benchmark, campaign, agent tuning, additional evaluations
  analysis/     paired tests, aggregation over seeds, transfer, behaviour
  plots/        figures of the article
configs/        parameters (YAML)
tests/          automated tests
data/           results per replication, analyses, model metadata
reports/        article (English and French), thesis, figures
docs/           correction plan and log
```

## Contact

Jean-Luc Mupasa Kalunga, 16mk293@esisalama.org
