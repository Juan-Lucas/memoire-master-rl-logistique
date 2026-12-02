"""Pannes par cycle ou par temps de fonctionnement (B3 du rapport complémentaire, 02/12/2026).

Dans la campagne, un camion tombe en panne avec une probabilité fixe à chaque cycle (2 % en
nominal, 10 % en pannes fréquentes) : la fréquence des pannes par heure dépend alors de la
politique. La variante ``per_time`` rend la probabilité proportionnelle au temps de
fonctionnement du cycle (trajets, chargement, déversement), à taux moyen égal pour un cycle
de référence de ``REFERENCE_ACTIVE_CYCLE_MIN`` minutes (cycle de l'Affectation fixe en
nominal, sans attente ni panne) : 1 − (1 − p)^(durée active / référence).

Les six heuristiques et les cinq modèles PPO entraînés dans chaque régime sont évalués, sans
réentraînement, dans les deux modèles de pannes, en nominal et en pannes fréquentes, sur les
graines 72 à 101 (``seeds.EXTENSION_EVAL_SEEDS``). On compare le classement, l'écart PPO −
MTWT et le temps de réparation subi par chaque politique.

    python -m memoire_master_rl_logistique.experiments.breakdown_model run DOSSIER \\
        --models data/results_v2/campagne --workers 4
    python -m memoire_master_rl_logistique.experiments.breakdown_model analyze DOSSIER
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from memoire_master_rl_logistique.analysis.statistical_tests import (
    average_over_training_seeds,
    paired_bootstrap_ci,
)
from memoire_master_rl_logistique.experiments.policies import HEURISTICS
from memoire_master_rl_logistique.experiments.run_benchmark import (
    PolicySpec,
    _run_tasks,
    policy_specs,
)
from memoire_master_rl_logistique.experiments.scenarios import SCENARIOS, Scenario
from memoire_master_rl_logistique.seeds import EXTENSION_EVAL_SEEDS
from memoire_master_rl_logistique.simulation.variants import NOMINAL_VARIANT, SimulationVariant

RESULTS_FILE = "breakdown_model_results.csv"
SUMMARY_FILE = "breakdown_model_summary.csv"
REGIMES = ("nominal", "high_breakdown")
MODELS = ("per_cycle", "per_time")
# Cycle de l'Affectation fixe en nominal, sans attente ni panne (§5.4 de l'article) ; vérifié
# par tests/test_breakdown_model.py sur les graines de sélection.
REFERENCE_ACTIVE_CYCLE_MIN = 22.7
PREFIX = "breakdown_"
PRODUCTIVITY, REPAIR = "productivity_tph", "repair_min_per_truck"


def scenario(regime: str, model: str, seeds: Sequence[int] = EXTENSION_EVAL_SEEDS) -> Scenario:
    """Régime ``regime`` avec le modèle de pannes ``model``."""
    if model not in MODELS:
        raise ValueError(f"Modèle de pannes inconnu : {model!r} (attendu : {MODELS})")
    variant = (SimulationVariant(breakdown_reference_min=REFERENCE_ACTIVE_CYCLE_MIN)
               if model == "per_time" else NOMINAL_VARIANT)
    return replace(SCENARIOS[regime], name=f"{PREFIX}{model}_{regime}", seeds=list(seeds),
                   variant=variant)


def evaluated_specs(regime: str, models_dir: Path | None) -> list[PolicySpec]:
    """Les six heuristiques, puis les cinq modèles PPO entraînés dans ``regime``."""
    if models_dir is None:
        return [PolicySpec(name) for name in HEURISTICS]
    specs = policy_specs(SCENARIOS[regime], models_dir, model_scenarios=[regime],
                         train_missing=False)
    return [s for s in specs if s.model_dir is None or s.name == "PPO"]


def run(out_dir: Path, models_dir: Path | None, workers: int = 1,
        seeds: Sequence[int] = EXTENSION_EVAL_SEEDS, regimes: Sequence[str] = REGIMES,
        overwrite: bool = False) -> Path:
    """Évalue chaque politique dans chaque (régime, modèle de pannes) ; une seule fois."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / RESULTS_FILE
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} existe déjà : l'évaluation ne se fait qu'une fois")
    tasks = [(scenario(r, m, seeds), spec, seed)
             for r in regimes for spec in evaluated_specs(r, models_dir)
             for m in MODELS for seed in seeds]
    print(f"{len(tasks)} épisodes", flush=True)
    rows = pd.DataFrame(_run_tasks(tasks, workers, progress=True))
    names = rows["scenario"].str.removeprefix(PREFIX)
    rows.insert(1, "model", names.str.split("_").str[:2].str.join("_"))
    rows.insert(2, "regime", names.str.split("_", n=2).str[2])
    rows.to_csv(out, index=False)
    print(f"Écrit : {out}")
    return out


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Par (régime, modèle de pannes, politique) : productivité, temps de réparation, rang,
    écart à MTWT (%, IC 95 % apparié), variation par rapport aux pannes par cycle, et tau de
    Kendall entre les classements des deux modèles de pannes."""
    data = average_over_training_seeds(results.drop(columns=["model", "regime"]))
    names = data["scenario"].str.removeprefix(PREFIX)
    data["model"] = names.str.split("_").str[:2].str.join("_")
    data["regime"] = names.str.split("_", n=2).str[2]
    rows = []
    for regime, d in data.groupby("regime", sort=False):
        means = {m: d[d["model"] == m].groupby("policy")[PRODUCTIVITY].mean() for m in MODELS}
        common = means["per_cycle"].index.intersection(means["per_time"].index)
        tau = float(kendalltau(means["per_cycle"].loc[common], means["per_time"].loc[common])[0])
        for model in MODELS:
            dm = d[d["model"] == model]
            piv = dm.pivot_table(index="seed", columns="policy", values=PRODUCTIVITY)
            ref = d[d["model"] == "per_cycle"].pivot_table(index="seed", columns="policy",
                                                          values=PRODUCTIVITY)
            repair = dm.groupby("policy")[REPAIR].mean()
            ranked = piv.mean().sort_values(ascending=False)
            for rank, (policy, mean) in enumerate(ranked.items(), 1):
                row = {"regime": regime, "model": model, "policy": policy, "rank": rank,
                       PRODUCTIVITY: mean, REPAIR: float(repair[policy]),
                       "tau_between_models": tau}
                if policy != "MTWT" and "MTWT" in piv:
                    diff = 100 * (piv[policy] - piv["MTWT"]) / piv["MTWT"]
                    low, high = paired_bootstrap_ci(diff.to_numpy())
                    row |= {"vs_mtwt_pct": float(diff.mean()), "vs_mtwt_ci_low": low,
                            "vs_mtwt_ci_high": high}
                if model == "per_time" and policy in ref:
                    change = 100 * (piv[policy] - ref[policy]) / ref[policy]
                    low, high = paired_bootstrap_ci(change.to_numpy())
                    row |= {"vs_per_cycle_pct": float(change.mean()),
                            "vs_per_cycle_ci_low": low, "vs_per_cycle_ci_high": high}
                rows.append(row)
    return pd.DataFrame(rows)


def analyze(out_dir: Path) -> pd.DataFrame:
    summary = summarise(pd.read_csv(out_dir / RESULTS_FILE))
    summary.to_csv(out_dir / SUMMARY_FILE, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(summary.round(3).to_string(index=False))
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("out_dir", type=Path)
    p_run.add_argument("--models", type=Path, default=None)
    p_run.add_argument("--workers", type=int, default=1)
    p_an = sub.add_parser("analyze")
    p_an.add_argument("out_dir", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.out_dir, args.models, args.workers)
    analyze(args.out_dir)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
