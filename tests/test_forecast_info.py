"""Lanceur de la comparaison des prévisions exacte et estimée (B5 du rapport complémentaire)."""

import pandas as pd
import pytest

from memoire_master_rl_logistique.experiments import forecast_info as fi
from memoire_master_rl_logistique.experiments.policies import HEURISTICS
from memoire_master_rl_logistique.seeds import EXTENSION_EVAL_SEEDS, TUNING_SEEDS
from memoire_master_rl_logistique.simulation.variants import SimulationVariant


def test_scenarios():
    sc = fi.scenario("high_load", "estimated")
    assert sc.name == "forecast_estimated_high_load"
    assert sc.variant == SimulationVariant(estimated_forecast=True)
    assert fi.scenario("nominal", "exact").variant == SimulationVariant()
    assert list(sc.seeds) == list(EXTENSION_EVAL_SEEDS)
    with pytest.raises(ValueError):
        fi.scenario("nominal", "oracle")


def test_experience_courte(tmp_path):
    out = fi.run(tmp_path, None, seeds=TUNING_SEEDS[:2])
    rows = pd.read_csv(out)
    assert len(rows) == 3 * 2 * len(HEURISTICS) * 2
    assert set(rows["regime"]) == set(fi.REGIMES) and set(rows["model"]) == set(fi.MODELS)
    with pytest.raises(FileExistsError):
        fi.run(tmp_path, None, seeds=TUNING_SEEDS[:2])
    summary = fi.analyze(tmp_path)
    assert summary.loc[summary["model"] == "estimated", "vs_exact_pct"].notna().all()
