"""Prévision des attentes sans information future (B5 du rapport complémentaire)."""

from dataclasses import replace
import math

import pytest

from memoire_master_rl_logistique.env.mine_env import STATUS_TO_DUMP, STATUS_TO_SHOVEL
from memoire_master_rl_logistique.experiments.policies import heuristic_policies, make_env
from memoire_master_rl_logistique.experiments.run_benchmark import run_single_episode
from memoire_master_rl_logistique.experiments.scenarios import SCENARIOS
from memoire_master_rl_logistique.seeds import TUNING_SEEDS
from memoire_master_rl_logistique.simulation.variants import SimulationVariant

SEED = TUNING_SEEDS[0]


def _env_mid_shift(regime="high_load", estimated=True, steps=150):
    sc = replace(SCENARIOS[regime], variant=SimulationVariant(estimated_forecast=estimated))
    env = make_env(sc)
    policy = heuristic_policies(sc)["Fixed"]
    obs, info = env.reset(seed=SEED)
    for _ in range(steps):
        obs, _, _, truncated, info = env.step(policy(obs, info, env))
        assert not truncated
    return env


def _perturb_future_draws(env):
    """Décale tout ce qui a été tiré mais n'est pas encore écoulé : arrivées des camions en
    route, fins de chargement et de déversement à venir, libération des ressources."""
    now = env.current_time_min
    changed = 0
    for i, truck in enumerate(env.trucks):
        if env.truck_statuses[i] in (STATUS_TO_SHOVEL, STATUS_TO_DUMP) and truck.available_at_min > now:
            truck.available_at_min += 3.0
            changed += 1
        if env.truck_load_end_min[i] > now and math.isfinite(env.truck_load_end_min[i]):
            env.truck_load_end_min[i] += 2.0
        if env._unload_end[i] > now:
            env._unload_end[i] += 2.0
    for res in [*env.shovels, *env.dumps]:
        if res.available_at_min > now:
            res.available_at_min += 2.0
    return changed


@pytest.mark.parametrize("regime", ["nominal", "high_load", "high_breakdown"])
def test_la_prevision_estimee_ignore_les_durees_futures(regime):
    env = _env_mid_shift(regime)
    before = env.forecast_free_at()
    assert _perturb_future_draws(env) > 0
    assert env.forecast_free_at() == before


def test_la_prevision_de_la_campagne_les_utilise():
    """Contrôle : la prévision de la campagne lit, elle, les durées déjà tirées."""
    env = _env_mid_shift(estimated=False)
    before = env.forecast_free_at()
    _perturb_future_draws(env)
    assert env.forecast_free_at() != before


def test_prevision_estimee_plausible():
    env = _env_mid_shift()
    shovels, dumps = env.forecast_free_at()
    now = env.current_time_min
    assert all(math.isfinite(t) and t >= now for t in [*shovels, *dumps])
    exact = _env_mid_shift(estimated=False).forecast_free_at()
    # Même ordre de grandeur que la prévision exacte (moins de 15 min d'écart par ressource).
    assert all(abs(a - b) < 15 for a, b in zip([*shovels, *dumps], [*exact[0], *exact[1]]))


def test_variante_par_defaut_inchangee_et_episode_complet():
    sc = SCENARIOS["nominal"]
    ref = run_single_episode(make_env(sc), heuristic_policies(sc)["MTWT"], SEED)
    same = replace(sc, variant=SimulationVariant(estimated_forecast=False))
    again = run_single_episode(make_env(same), heuristic_policies(same)["MTWT"], SEED)
    timing = [k for k in ref if k.endswith(("_time_ms_mean", "_time_ms_max"))]
    assert {k: v for k, v in again.items() if k not in timing} == \
        {k: v for k, v in ref.items() if k not in timing}
    est = replace(sc, variant=SimulationVariant(estimated_forecast=True))
    kpis = run_single_episode(make_env(est), heuristic_policies(est)["MTWT"], SEED)
    assert kpis["productivity_tph"] > 0.9 * ref["productivity_tph"]
