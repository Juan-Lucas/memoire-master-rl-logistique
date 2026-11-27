"""Sensibilité de l'horizon à l'intervalle de référence Δ̄ (T4 du rapport du 17/11/2026)."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from memoire_master_rl_logistique.experiments import retraining as rt
from memoire_master_rl_logistique.experiments.scenarios import SCENARIOS
from memoire_master_rl_logistique.rl import agent_variants as av
from memoire_master_rl_logistique.rl.model_loading import model_file
from memoire_master_rl_logistique.rl.model_paths import model_dir
from memoire_master_rl_logistique.rl.time_discount import (
    REFERENCE_DECISION_INTERVAL_MIN,
    per_minute_gamma,
)
from memoire_master_rl_logistique.seeds import TRAIN_SEEDS

NOMINAL = SCENARIOS["nominal"]
ROOT = Path(__file__).resolve().parents[1]
FIRST_ROUND = ROOT / "data" / "results_v2" / "reentrainements"


def test_gamma_par_minute_selon_l_intervalle():
    assert per_minute_gamma(0.995) == pytest.approx(0.995 ** (1 / 1.89))
    for dbar in (1.5, 2.5):
        g = per_minute_gamma(0.995, dbar)
        assert g == pytest.approx(0.995 ** (1 / dbar))
        assert g ** dbar == pytest.approx(0.995)  # une décision de durée Δ̄ vaut γ
    # Horizon Δ̄ / (1 − γ) : 300, 378 et 500 min.
    assert [round(d / (1 - 0.995)) for d in (1.5, 1.89, 2.5)] == [300, 378, 500]
    with pytest.raises(ValueError):
        per_minute_gamma(0.995, 0.0)


def test_deux_variantes_qui_ne_changent_que_l_intervalle():
    discount = av.load_variants(group="discount")
    assert list(discount) == ["PPO-dbar-1.5", "PPO-dbar-2.5"]
    for name, dbar in zip(discount, (1.5, 2.5), strict=True):
        v = discount[name]
        assert v.algorithm == "PPO" and v.reference_interval_min == dbar
        assert v.reward_weights == tuple(NOMINAL.reward_weights)
        assert not (v.drop_route_wait or v.no_wait_action or v.double_q or v.fuel_in_reward)
        assert v.as_dict()["reference_interval_min"] == dbar
    assert set(av.load_variants()) == set(discount) | set(av.load_variants(group="diagnostic"))
    with pytest.raises(ValueError):
        av.load_variants(group="inconnu")
    with pytest.raises(ValueError):
        av.AgentVariant("x", "PPO", (1.0, 0.1, 0.05, 0.3), reference_interval_min=-1.0)


def test_premiers_reentrainements_toujours_valides():
    """La clé T4 n'apparaît pas dans la description des six premières variantes : leurs
    métadonnées, déjà écrites, restent conformes."""
    for v in av.load_variants(group="diagnostic").values():
        assert "reference_interval_min" not in v.as_dict()
    if not FIRST_ROUND.exists():
        pytest.skip("modèles des premiers réentraînements absents")
    for name, v in av.load_variants(group="diagnostic").items():
        rt.check_variant_metadata(FIRST_ROUND / f"{name}_seed1", v)


def test_dix_entrainements_t4():
    jobs = rt.variant_jobs(group="discount")
    assert len(jobs) == 10 and {j.algorithm() for j in jobs} == {"PPO"}
    assert len(rt.variant_jobs()) == 30  # le groupe par défaut reste celui du diagnostic


def test_evaluation_t4_sans_dqn(tmp_path):
    """Évaluation du groupe T4 : MTWT, Affectation fixe, PPO de la campagne, variantes ; pas
    de DQN."""
    camp, root = tmp_path / "campagne", tmp_path / "t4"
    for s in TRAIN_SEEDS:
        for path in (model_file(model_dir(camp, "PPO", "nominal", s), "PPO"),
                     *(model_file(rt.VariantJob(n, s).directory(root), "PPO")
                       for n in av.load_variants(group="discount"))):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    tasks = rt.evaluation_tasks(root, camp, seeds=[72], group="discount")
    assert [t.policy for t in tasks].count("DQN") == 0
    assert len(tasks) == 2 + 5 + 10


def test_variante_entrainee_porte_son_intervalle(tmp_path):
    scenario = replace(NOMINAL, total_timesteps=1_024, episode_minutes=60.0)
    variant = av.load_variants()["PPO-dbar-2.5"]
    directory = rt.VariantJob(variant.name, 1).directory(tmp_path)
    rt.train_variant(variant, scenario, 1, directory)
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    assert meta["training"]["gamma_per_minute"] == pytest.approx(0.995 ** (1 / 2.5))
    assert meta["training"]["gamma_per_minute"] != pytest.approx(
        0.995 ** (1 / REFERENCE_DECISION_INTERVAL_MIN))
    assert meta["training"]["agent_variant"] == variant.as_dict()
    rt.check_variant_metadata(directory, variant)
    with pytest.raises(ValueError):
        rt.check_variant_metadata(directory, av.load_variants()["PPO-dbar-1.5"])
