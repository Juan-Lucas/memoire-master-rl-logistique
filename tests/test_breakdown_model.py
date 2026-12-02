"""Pannes par cycle ou par temps de fonctionnement (B3 du rapport complémentaire)."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from memoire_master_rl_logistique.experiments import breakdown_model as bm
from memoire_master_rl_logistique.experiments.policies import HEURISTICS, heuristic_policies, make_env
from memoire_master_rl_logistique.experiments.run_benchmark import run_single_episode
from memoire_master_rl_logistique.experiments.scenarios import SCENARIOS
from memoire_master_rl_logistique.seeds import EXTENSION_EVAL_SEEDS, TUNING_SEEDS
from memoire_master_rl_logistique.simulation.variants import SimulationVariant

SEED = TUNING_SEEDS[0]


def _episode(regime, variant, policy="Fixed", seed=SEED):
    sc = replace(SCENARIOS[regime], variant=variant)
    env = make_env(sc, log_cycles=True)
    kpis = run_single_episode(env, heuristic_policies(sc)[policy], seed)
    return env, kpis


def _breakdowns(env):
    return sum(c.repair_min > 0 for c in env.cycle_log if c.kind == "cycle")


def test_reference_egale_au_cycle_actif_de_l_affectation_fixe():
    """22,7 min : durée active moyenne d'un cycle de l'Affectation fixe en nominal (hors
    premier cycle depuis le parc), mesurée sur les graines de sélection."""
    active = []
    for seed in TUNING_SEEDS[:5]:
        env, _ = _episode("nominal", SimulationVariant(), seed=seed)
        active += [c.travel_to_shovel_min + c.load_min + c.travel_to_dump_min + c.unload_min
                   for c in env.cycle_log if c.kind == "cycle" and c.start_min > 0]
    assert np.mean(active) == pytest.approx(bm.REFERENCE_ACTIVE_CYCLE_MIN, rel=0.03)


def test_probabilite_selon_la_duree_active():
    """Référence immense : presque aucune panne ; référence minuscule : une panne à chaque
    cycle ; à la référence de 22,7 min, le nombre de pannes reste du même ordre."""
    env_none, _ = _episode("high_breakdown", SimulationVariant(breakdown_reference_min=1e9))
    env_all, _ = _episode("high_breakdown", SimulationVariant(breakdown_reference_min=1e-6))
    env_cycle, _ = _episode("high_breakdown", SimulationVariant())
    env_time, _ = _episode("high_breakdown",
                           SimulationVariant(breakdown_reference_min=bm.REFERENCE_ACTIVE_CYCLE_MIN))
    cycles_all = sum(c.kind == "cycle" for c in env_all.cycle_log)
    assert _breakdowns(env_none) == 0
    assert _breakdowns(env_all) == cycles_all
    assert 0.5 * _breakdowns(env_cycle) <= _breakdowns(env_time) <= 1.5 * _breakdowns(env_cycle)
    with pytest.raises(ValueError):
        SimulationVariant(breakdown_reference_min=0.0)


def test_sans_pannes_le_modele_ne_change_rien():
    """Sans pannes (probabilité nulle), les deux modèles donnent exactement le même épisode."""
    base = replace(SCENARIOS["nominal"], breakdown_probability=0.0)
    kpis = []
    for variant in (SimulationVariant(), SimulationVariant(breakdown_reference_min=22.7)):
        sc = replace(base, variant=variant)
        kpis.append(run_single_episode(make_env(sc), heuristic_policies(sc)["MTWT"], SEED))
    assert kpis[0]["productivity_tph"] == kpis[1]["productivity_tph"]
    assert kpis[0]["specific_fuel_l_per_ton"] == kpis[1]["specific_fuel_l_per_ton"]


def test_scenarios_et_graines():
    sc = bm.scenario("high_breakdown", "per_time")
    assert sc.name == "breakdown_per_time_high_breakdown"
    assert sc.variant.breakdown_reference_min == bm.REFERENCE_ACTIVE_CYCLE_MIN
    assert bm.scenario("nominal", "per_cycle").variant == SimulationVariant()
    assert list(sc.seeds) == list(EXTENSION_EVAL_SEEDS) == list(range(72, 102))
    with pytest.raises(ValueError):
        bm.scenario("nominal", "per_hour")


def test_experience_courte(tmp_path):
    """Heuristiques seules, deux graines de sélection : lignes, régimes, modèles et résumé."""
    out = bm.run(tmp_path, None, seeds=TUNING_SEEDS[:2])
    rows = pd.read_csv(out)
    assert len(rows) == 2 * len(bm.MODELS) * len(HEURISTICS) * 2
    assert set(rows["regime"]) == set(bm.REGIMES) and set(rows["model"]) == set(bm.MODELS)
    with pytest.raises(FileExistsError):
        bm.run(tmp_path, None, seeds=TUNING_SEEDS[:2])
    summary = bm.analyze(tmp_path)
    per_time = summary[summary["model"] == "per_time"]
    assert per_time["vs_per_cycle_pct"].notna().all()
    assert summary["tau_between_models"].between(-1, 1).all()
