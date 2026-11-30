"""Panne de verse et fermeture de piste pendant le poste (M3 du rapport du 17/11/2026)."""

import pandas as pd
import pytest

from memoire_master_rl_logistique.env.mine_env import MineEnv
from memoire_master_rl_logistique.env.observation_builder import observation_layout
from memoire_master_rl_logistique.experiments import disruptions as dis
from memoire_master_rl_logistique.experiments.policies import HEURISTICS, heuristic_policies, make_env
from memoire_master_rl_logistique.experiments.run_benchmark import run_single_episode
from memoire_master_rl_logistique.simulation.graph_model import build_mine_graph
from memoire_master_rl_logistique.simulation.variants import SimulationVariant

SEED = 20_000  # graine de sélection
DUMP_OUTAGE = SimulationVariant(dump_outages=(dis.DUMP_OUTAGE_WINDOW,))
ROAD_CLOSURE = SimulationVariant(road_closures=dis.CLOSED_ROADS)
DIRECT_KM = (1.5 + 2.8) * 0.8  # piste directe pelle 1 – verse 1
DETOUR_KM = 1.5 + 2.8          # par le carrefour


def _episode(variant, policy="Fixed", seed=SEED):
    scenario = dis.replace(dis.regime_scenario(dis.REFERENCE, [seed]), variant=variant)
    env = make_env(scenario, log_cycles=True)
    policy_fn = (heuristic_policies(scenario)[policy] if isinstance(policy, str) else policy)
    return env, run_single_episode(env, policy_fn, seed)


# --- Panne de verse -----------------------------------------------------------------------

def test_disponibilite_de_la_verse():
    v = DUMP_OUTAGE
    assert v.dump_ready_at(0, 100.0) == 100.0
    assert v.dump_ready_at(0, 150.0) == 240.0
    assert v.dump_ready_at(1, 150.0) == 150.0            # autre verse
    assert v.dump_ready_at(0, 150.0, now=110.0) == 150.0  # pas encore commencée
    assert v.dump_ready_at(0, 150.0, now=130.0) == 240.0
    assert v.shovel_ready_at(0, 150.0) == 150.0          # les pelles ne sont pas touchées
    with pytest.raises(ValueError):
        SimulationVariant(dump_outages=((0, 50.0, 40.0),))


def test_aucun_deversement_pendant_la_panne_de_verse():
    env, kpis = _episode(DUMP_OUTAGE)
    _, kpis_ref = _episode(SimulationVariant())
    unloads = [(c.end_min - c.repair_min - c.unload_min) for c in env.cycle_log
               if c.kind == "cycle" and c.dump_id == "D1"]
    assert unloads and not any(120.0 <= t < 240.0 - 1e-9 for t in unloads)
    assert any(t >= 240.0 - 1e-9 for t in unloads)  # la verse reprend après la panne
    assert kpis["productivity_tph"] < kpis_ref["productivity_tph"]


def test_la_prevision_voit_la_panne_de_verse_une_fois_commencee():
    env = MineEnv(variant=DUMP_OUTAGE, breakdown_probability=0.0)
    env.reset(seed=SEED)
    assert env.forecast_free_at()[1][0] < 120.0
    env.current_time_min = 130.0
    for d in env.dumps:
        d.available_at_min = 0.0
    _, dumps = env.forecast_free_at()
    assert dumps[0] == 240.0 and dumps[1] == 130.0


def test_mtwt_evite_la_verse_en_panne():
    """MTWT voit la panne et envoie moins de cycles à la verse 1 pendant la panne que
    l'Affectation fixe, qui ne regarde pas les files."""
    def share_d1(env):
        during = [c for c in env.cycle_log if c.kind == "cycle" and 120.0 <= c.start_min < 240.0]
        return sum(c.dump_id == "D1" for c in during) / max(len(during), 1)
    env_mtwt, _ = _episode(DUMP_OUTAGE, "MTWT")
    env_fixed, _ = _episode(DUMP_OUTAGE, "Fixed")
    assert share_d1(env_mtwt) < share_d1(env_fixed)


# --- Fermeture de piste -------------------------------------------------------------------

def test_fermeture_et_reouverture_du_graphe():
    g = build_mine_graph()
    assert g.shortest_distance("shovel_1", "dump_1") == pytest.approx(DIRECT_KM)
    g.get_edge("shovel_1", "dump_1").road_state = 0.8
    g.set_closed(frozenset({("shovel_1", "dump_1")}))
    assert g.shortest_path("shovel_1", "dump_1") == ["shovel_1", "junction_1", "dump_1"]
    assert g.shortest_distance("shovel_1", "dump_1") == pytest.approx(DETOUR_KM)
    assert g.shortest_distance("dump_1", "shovel_1") == pytest.approx(DIRECT_KM)  # autre sens
    g.set_closed(frozenset())
    assert g.shortest_distance("shovel_1", "dump_1") == pytest.approx(DIRECT_KM)
    assert g.get_edge("shovel_1", "dump_1").road_state == 0.8  # état de piste conservé
    with pytest.raises(ValueError):
        g.set_closed(frozenset({("shovel_1", "shovel_2")}))


def test_aretes_fermees_selon_l_heure():
    assert ROAD_CLOSURE.closed_edges(100.0) == frozenset()
    assert ROAD_CLOSURE.closed_edges(120.0) == {("shovel_1", "dump_1"), ("dump_1", "shovel_1")}
    assert ROAD_CLOSURE.closed_edges(240.0) == frozenset()
    with pytest.raises(ValueError):
        SimulationVariant(road_closures=(("dump_1", "dump_1", 0.0, 1.0),))


def test_l_observation_voit_la_fermeture():
    """Un camion à la verse 1 voit la pelle 1 plus loin pendant la fermeture."""
    distance = observation_layout(3, 2)["distance_to_shovel"]
    env = MineEnv(variant=ROAD_CLOSURE, breakdown_probability=0.0)
    env.reset(seed=SEED)
    env.truck_locations[env.current_truck_idx] = "dump_1"
    before = env._observe()[0][distance][0]
    env.current_time_min = 130.0
    during = env._observe()[0][distance][0]
    env.current_time_min = 250.0
    after = env._observe()[0][distance][0]
    assert during == pytest.approx(before * DETOUR_KM / DIRECT_KM)
    assert after == pytest.approx(before)


def test_les_trajets_prennent_le_detour_pendant_la_fermeture():
    """Toujours la route pelle 1 – verse 1 : les kilomètres des cycles augmentent avec la
    fermeture, et la distance enregistrée suit le chemin réellement parcouru."""
    always_s1_d1 = lambda obs, info, env: 0  # noqa: E731
    env, kpis = _episode(ROAD_CLOSURE, always_s1_d1)
    env_ref, kpis_ref = _episode(SimulationVariant(), always_s1_d1)
    assert env.episode_cycle_km > env_ref.episode_cycle_km
    per_cycle = [env.episode_cycle_km / env.episode_cycle_count,
                 env_ref.episode_cycle_km / env_ref.episode_cycle_count]
    assert per_cycle[1] < per_cycle[0] < DETOUR_KM + DETOUR_KM
    assert kpis["productivity_tph"] <= kpis_ref["productivity_tph"]


@pytest.mark.parametrize("variant", [
    SimulationVariant(dump_outages=((0, 2000.0, 3000.0),)),
    SimulationVariant(road_closures=(("shovel_1", "dump_1", 2000.0, 3000.0),)),
])
@pytest.mark.parametrize("policy", ["Fixed", "MTWT"])
def test_perturbation_apres_le_poste_rien_ne_change(variant, policy):
    """Une perturbation bien après le poste (cycles en cours menés à terme compris) redonne
    exactement le simulateur nominal : le nouveau code ne change rien avant qu'elle commence."""
    _, kpis = _episode(variant, policy)
    _, kpis_ref = _episode(SimulationVariant(), policy)
    for key in ("productivity_tph", "specific_fuel_l_per_ton", "queue_wait_min_per_truck",
                "total_reward"):
        assert kpis[key] == kpis_ref[key]


# --- Lanceur ------------------------------------------------------------------------------

def test_experience_courte_panne_de_verse_et_fermeture(tmp_path):
    regimes = (dis.REFERENCE, dis.DUMP_OUTAGE, dis.ROAD_CLOSURE)
    out = dis.run(tmp_path, None, regimes=regimes, seeds=(SEED, SEED + 1))
    rows = pd.read_csv(out)
    assert len(rows) == 3 * len(HEURISTICS) * 2
    summary, recovery = dis.analyze(tmp_path)
    dump = summary[summary["regime"] == dis.DUMP_OUTAGE].set_index("policy")
    assert (dump["loss_vs_reference_pct"] > 0).all()
    assert set(recovery["regime"]) == {dis.DUMP_OUTAGE, dis.ROAD_CLOSURE}
    assert set(recovery["policy"]) == set(HEURISTICS)
