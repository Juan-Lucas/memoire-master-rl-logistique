"""Repli des agents tabulaires sur un état inconnu (T7 du rapport du 17/11/2026).

Quand l'état discrétisé n'est pas dans la Q-table, Q-Learning et SARSA jouent l'action 0
(pelle 1, verse 1). On compare trois replis, sans rien réentraîner, avec les cinq modèles
de la campagne de chaque agent et de chaque régime principal :

- ``action0`` : l'action 0, comme dans la campagne ;
- ``MTWT`` : l'action que choisirait MTWT dans la même situation ;
- ``random`` : une affectation tirée uniformement (jamais ATTENDRE), fixée par l'état
  observé (hachage CRC32 de l'observation) : reproductible d'un processus à l'autre.

Le repli ne change que les décisions prises sur un état inconnu ; leur part est mesurée
(``default_action_pct``). Évaluation unique sur les graines 72 à 101
(``seeds.EXTENSION_EVAL_SEEDS``), MTWT compris comme repère, toutes comparaisons appariées.

    python -m memoire_master_rl_logistique.experiments.tabular_fallback evaluate DOSSIER \\
        --campaign data/results_v2/campagne --workers 4
    python -m memoire_master_rl_logistique.experiments.tabular_fallback analyze DOSSIER
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
import time
import zlib

import numpy as np
import pandas as pd

from memoire_master_rl_logistique.analysis.statistical_tests import paired_bootstrap_ci
from memoire_master_rl_logistique.experiments.policies import (
    PolicyFn,
    heuristic_policies,
    make_env,
)
from memoire_master_rl_logistique.experiments.run_benchmark import run_single_episode
from memoire_master_rl_logistique.experiments.scenarios import SCENARIOS, Scenario
from memoire_master_rl_logistique.rl.model_loading import load_model, model_file
from memoire_master_rl_logistique.rl.model_metadata import EnvConfig
from memoire_master_rl_logistique.rl.model_paths import model_dir
from memoire_master_rl_logistique.rl.tabular_training import DEFAULT_ACTION, TabularPolicy
from memoire_master_rl_logistique.seeds import EXTENSION_EVAL_SEEDS, TRAIN_SEEDS

RESULTS_FILE = "tabular_fallback_results.csv"
SUMMARY_FILE = "tabular_fallback_summary.csv"
REGIMES = ("nominal", "high_load", "high_breakdown")
ALGORITHMS = ("Q-Learning", "SARSA")
FALLBACKS = ("action0", "MTWT", "random")
REFERENCE = "action0"
PRODUCTIVITY, FUEL = "productivity_tph", "specific_fuel_l_per_ton"
METRICS = (PRODUCTIVITY, FUEL, "default_action_pct")


def random_assignment(observation: np.ndarray, n_assignments: int) -> int:
    """Affectation « aléatoire » fixée par l'observation : uniforme sur les états, mais
    identique d'un lancement et d'un processus à l'autre (``hash`` de Python ne l'est pas)."""
    seed = zlib.crc32(np.ascontiguousarray(observation, dtype=np.float32).tobytes())
    return int(np.random.default_rng(seed).integers(n_assignments))


def fallback_policy_fn(agent: TabularPolicy, fallback: str, scenario: Scenario) -> PolicyFn:
    """Politique gloutonne de ``agent`` ; ``fallback`` décide sur les états inconnus."""
    if fallback not in FALLBACKS:
        raise ValueError(f"Repli inconnu : {fallback!r} (attendu : {FALLBACKS})")
    mtwt = heuristic_policies(scenario)["MTWT"] if fallback == "MTWT" else None
    n_assignments = scenario.shovel_count * scenario.dump_count  # ATTENDRE exclu

    def policy_fn(obs, info, env):
        action = agent.lookup(obs)
        if action is not None:
            return action
        if fallback == "MTWT":
            return mtwt(obs, info, env)
        if fallback == "random":
            return random_assignment(obs, n_assignments)
        return DEFAULT_ACTION

    policy_fn.tabular_agent = agent  # couverture de la Q-table mesurée par run_single_episode
    return policy_fn


@dataclass(frozen=True)
class Task:
    regime: str
    policy: str  # "MTWT" ou un algorithme tabulaire
    fallback: str | None
    train_seed: int | None
    model_dir: str | None
    seed: int


def regime_scenario(name: str, seeds: Sequence[int] = EXTENSION_EVAL_SEEDS) -> Scenario:
    return replace(SCENARIOS[name], seeds=list(seeds))


def evaluation_tasks(campaign_dir: Path, seeds: Sequence[int] = EXTENSION_EVAL_SEEDS,
                     regimes: Sequence[str] = REGIMES) -> list[Task]:
    """MTWT, puis chaque (algorithme, graine d'entraînement, repli), dans chaque régime."""
    policies = []
    for regime in regimes:
        policies.append((regime, "MTWT", None, None, None))
        for algo in ALGORITHMS:
            for train_seed in TRAIN_SEEDS:
                directory = model_dir(campaign_dir, algo, regime, train_seed)
                if not model_file(directory, algo).exists():
                    raise FileNotFoundError(f"Modèle introuvable : {directory}")
                policies += [(regime, algo, fb, train_seed, str(directory)) for fb in FALLBACKS]
    return [Task(*p, seed) for p in policies for seed in seeds]


_CACHE: dict[tuple, PolicyFn] = {}


def _policy(task: Task, scenario: Scenario) -> PolicyFn:
    key = (task.regime, task.policy, task.fallback, task.model_dir)
    if key not in _CACHE:
        if task.model_dir is None:
            _CACHE[key] = heuristic_policies(scenario)[task.policy]
        else:
            agent = load_model(Path(task.model_dir), task.policy, make_env(scenario),
                               trained_on=EnvConfig.from_scenario(SCENARIOS[task.regime]))
            _CACHE[key] = fallback_policy_fn(agent, task.fallback, scenario)
    return _CACHE[key]


def _evaluate(task: Task) -> dict:
    scenario = regime_scenario(task.regime)
    kpis = run_single_episode(make_env(scenario), _policy(task, scenario), task.seed, task.policy)
    return {"regime": task.regime, "policy": task.policy, "fallback": task.fallback,
            "train_seed": task.train_seed, "seed": task.seed,
            PRODUCTIVITY: kpis[PRODUCTIVITY], FUEL: kpis[FUEL],
            "default_action_pct": kpis.get("default_action_pct", 0.0),
            "wait_share_pct": kpis["wait_share_pct"]}


def _run(tasks: list[Task], workers: int) -> list[dict]:
    """Évalue les épisodes dans l'ordre ; affiche l'avancement tous les 10 %."""
    step, rows, start = max(1, len(tasks) // 10), [], time.perf_counter()

    def progress(done: int) -> None:
        if done % step == 0 or done == len(tasks):
            print(f"  {done}/{len(tasks)} épisodes ({time.perf_counter() - start:.0f} s)",
                  flush=True)

    if workers == 1:
        for i, task in enumerate(tasks, 1):
            rows.append(_evaluate(task))
            progress(i)
        return rows
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(_evaluate, tasks,
                                         chunksize=max(1, len(tasks) // (8 * workers))), 1):
            rows.append(row)
            progress(i)
    return rows


def evaluate(root: str | Path, campaign_dir: str | Path, workers: int = 4,
             seeds: Sequence[int] = EXTENSION_EVAL_SEEDS,
             regimes: Sequence[str] = REGIMES) -> Path:
    """Évalue une seule fois ; refuse d'écraser un résultat existant."""
    root = Path(root)
    out = root / RESULTS_FILE
    if out.exists():
        raise FileExistsError(f"{out} existe déjà : l'évaluation ne se fait qu'une fois")
    tasks = evaluation_tasks(Path(campaign_dir), seeds, regimes)
    for task in {(t.regime, t.policy, t.fallback, t.model_dir): t for t in tasks}.values():
        _policy(task, regime_scenario(task.regime))  # contrôle des modèles avant calcul
    print(f"{len(tasks)} épisodes ({workers} processus)", flush=True)
    rows = _run(tasks, workers)
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Écrit : {out}")
    return out


# --- Analyse ----------------------------------------------------------------------------

def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Par (régime, algorithme, repli) : moyennes sur les réplications (moyenne des 5 modèles
    par réplication), part maximale d'états inconnus sur un épisode, et écarts de
    productivité et de carburant par tonne au repli ``action0``, en %, avec IC bootstrap
    apparié sur les réplications."""
    rows = []
    agents = results[results["fallback"].notna()]
    for (regime, algo), group in agents.groupby(["regime", "policy"], sort=False):
        per_seed = group.groupby(["fallback", "seed"])[list(METRICS)].mean()
        ref = per_seed.loc[REFERENCE]
        mtwt = results[(results["regime"] == regime) & (results["policy"] == "MTWT")] \
            .set_index("seed")[PRODUCTIVITY]
        for fallback in FALLBACKS:
            data = per_seed.loc[fallback]
            row = {"regime": regime, "policy": algo, "fallback": fallback,
                   **{m: data[m].mean() for m in METRICS},
                   "default_action_pct_max": group.loc[group["fallback"] == fallback,
                                                       "default_action_pct"].max(),
                   "productivity_vs_mtwt_pct": float(
                       (100 * (data[PRODUCTIVITY] - mtwt) / mtwt).mean())}
            if fallback != REFERENCE:
                for metric in (PRODUCTIVITY, FUEL):
                    diff = 100 * (data[metric] - ref[metric]) / ref[metric]
                    low, high = paired_bootstrap_ci(diff.to_numpy())
                    row |= {f"{metric}_vs_action0_pct": float(diff.mean()),
                            f"{metric}_vs_action0_ci_low": low,
                            f"{metric}_vs_action0_ci_high": high}
            rows.append(row)
    return pd.DataFrame(rows)


def analyze(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    summary = summarise(pd.read_csv(root / RESULTS_FILE))
    summary.to_csv(root / SUMMARY_FILE, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(summary.round(3).to_string(index=False))
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_ev = sub.add_parser("evaluate", help="évaluer les trois replis (une seule fois)")
    p_ev.add_argument("root", type=Path, help="dossier des résultats")
    p_ev.add_argument("--campaign", type=Path, required=True,
                      help="dossier de la campagne (modèles tabulaires)")
    p_ev.add_argument("--workers", type=int, default=4)
    p_an = sub.add_parser("analyze", help="résumer les résultats")
    p_an.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    if args.command == "evaluate":
        evaluate(args.root, args.campaign, args.workers)
    analyze(args.root)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
