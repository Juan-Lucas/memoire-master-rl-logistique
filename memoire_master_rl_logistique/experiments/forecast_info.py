"""Prévision des attentes avec ou sans durées déjà tirées (B5 du rapport complémentaire).

Dans la campagne, les attentes prévues (observation de PPO, MTWT, FIFO) utilisent les heures
d'arrivée des camions en route et les fins de service déjà tirées par le simulateur : une
information qu'un système de gestion de flotte n'a qu'en estimation. Le mode ``estimated``
(``SimulationVariant.estimated_forecast``) n'utilise que les événements passés et les durées
moyennes. Les six heuristiques et les cinq modèles PPO entraînés dans chaque régime sont
évalués, sans réentraînement, dans les deux modes et les trois régimes principaux, sur les
graines 72 à 101 (``seeds.EXTENSION_EVAL_SEEDS``).

    python -m memoire_master_rl_logistique.experiments.forecast_info run DOSSIER \\
        --models data/results_v2/campagne --workers 4
    python -m memoire_master_rl_logistique.experiments.forecast_info analyze DOSSIER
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

RESULTS_FILE = "forecast_info_results.csv"
SUMMARY_FILE = "forecast_info_summary.csv"
REGIMES = ("nominal", "high_load", "high_breakdown")
MODELS = ("exact", "estimated")
PREFIX = "forecast_"
PRODUCTIVITY, REPAIR = "productivity_tph", "queue_wait_min_per_truck"


def scenario(regime: str, model: str, seeds: Sequence[int] = EXTENSION_EVAL_SEEDS) -> Scenario:
    """Régime ``regime`` avec la prévision ``model`` (exacte ou estimée)."""
    if model not in MODELS:
        raise ValueError(f"Prévision inconnue : {model!r} (attendu : {MODELS})")
    variant = (SimulationVariant(estimated_forecast=True) if model == "estimated"
               else NOMINAL_VARIANT)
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
    """Évalue chaque politique dans chaque (régime, prévision) ; une seule fois."""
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
    rows.insert(1, "model", names.str.split("_").str[0])
    rows.insert(2, "regime", names.str.split("_", n=1).str[1])
    rows.to_csv(out, index=False)
    print(f"Écrit : {out}")
    return out


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Par (régime, prévision, politique) : productivité, attente en file, rang, écart à MTWT
    (%, IC 95 % apparié), variation par rapport à la prévision exacte, et tau de Kendall entre
    les classements des deux prévisions."""
    data = average_over_training_seeds(results.drop(columns=["model", "regime"]))
    names = data["scenario"].str.removeprefix(PREFIX)
    data["model"] = names.str.split("_").str[0]
    data["regime"] = names.str.split("_", n=1).str[1]
    rows = []
    for regime, d in data.groupby("regime", sort=False):
        means = {m: d[d["model"] == m].groupby("policy")[PRODUCTIVITY].mean() for m in MODELS}
        common = means["exact"].index.intersection(means["estimated"].index)
        tau = float(kendalltau(means["exact"].loc[common], means["estimated"].loc[common])[0])
        for model in MODELS:
            dm = d[d["model"] == model]
            piv = dm.pivot_table(index="seed", columns="policy", values=PRODUCTIVITY)
            ref = d[d["model"] == "exact"].pivot_table(index="seed", columns="policy",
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
                if model == "estimated" and policy in ref:
                    change = 100 * (piv[policy] - ref[policy]) / ref[policy]
                    low, high = paired_bootstrap_ci(change.to_numpy())
                    row |= {"vs_exact_pct": float(change.mean()),
                            "vs_exact_ci_low": low, "vs_exact_ci_high": high}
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
