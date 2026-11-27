"""Repli des agents tabulaires sur un état inconnu (T7 du rapport du 17/11/2026)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from memoire_master_rl_logistique.experiments import tabular_fallback as tf
from memoire_master_rl_logistique.experiments.policies import heuristic_policies, make_env
from memoire_master_rl_logistique.experiments.run_benchmark import run_single_episode
from memoire_master_rl_logistique.experiments.scenarios import SCENARIOS
from memoire_master_rl_logistique.rl.discretize import _discretize_obs
from memoire_master_rl_logistique.rl.model_loading import model_file
from memoire_master_rl_logistique.rl.model_paths import model_dir
from memoire_master_rl_logistique.rl.tabular_training import DEFAULT_ACTION, TabularPolicy
from memoire_master_rl_logistique.seeds import EXTENSION_EVAL_SEEDS, TRAIN_SEEDS, TUNING_SEEDS

NOMINAL = SCENARIOS["nominal"]
SEED = TUNING_SEEDS[0]


def _first_obs():
    env = make_env(NOMINAL)
    obs, info = env.reset(seed=SEED)
    return env, obs, info


# --- Q-table et repli ---------------------------------------------------------------------

def test_lookup_rend_none_sur_etat_inconnu_et_predict_garde_l_action_0():
    _, obs, _ = _first_obs()
    agent = TabularPolicy({})
    assert agent.lookup(obs) is None
    assert agent.predict(obs) == DEFAULT_ACTION
    assert agent.coverage() == {"known_state_pct": 0.0, "default_action_pct": 100.0}


def test_etat_connu_le_repli_ne_change_rien():
    env, obs, info = _first_obs()
    state = _discretize_obs(obs, 6, 3, 2, TabularPolicy({}).state_feature)
    q = np.zeros(env.action_space.n)
    q[4] = 1.0
    for fallback in tf.FALLBACKS:
        agent = TabularPolicy({state: q})
        assert tf.fallback_policy_fn(agent, fallback, NOMINAL)(obs, info, env) == 4
        assert agent.coverage()["default_action_pct"] == 0.0


def test_repli_mtwt_rejoue_exactement_mtwt_avec_une_table_vide():
    mtwt = run_single_episode(make_env(NOMINAL), heuristic_policies(NOMINAL)["MTWT"], SEED)
    agent = TabularPolicy({})
    kpis = run_single_episode(make_env(NOMINAL), tf.fallback_policy_fn(agent, "MTWT", NOMINAL),
                              SEED)
    assert kpis["productivity_tph"] == mtwt["productivity_tph"]
    assert kpis["specific_fuel_l_per_ton"] == mtwt["specific_fuel_l_per_ton"]
    assert kpis["default_action_pct"] == 100.0


def test_repli_action0_rejoue_la_politique_de_la_campagne():
    agent = TabularPolicy({})
    ref = run_single_episode(make_env(NOMINAL), lambda o, i, e: DEFAULT_ACTION, SEED)
    kpis = run_single_episode(make_env(NOMINAL),
                              tf.fallback_policy_fn(agent, "action0", NOMINAL), SEED)
    assert kpis["productivity_tph"] == ref["productivity_tph"]


def test_repli_aleatoire_reproductible_jamais_attendre_et_uniforme():
    rng = np.random.default_rng(0)
    observations = rng.random((6000, 23), dtype=np.float32)
    actions = np.array([tf.random_assignment(o, 6) for o in observations])
    assert actions.min() >= 0 and actions.max() <= 5  # 6 = ATTENDRE, jamais tiré
    assert np.all(np.bincount(actions, minlength=6) > 850)  # environ 1 000 chacune
    assert tf.random_assignment(observations[0], 6) == actions[0]
    agent = TabularPolicy({})
    a = run_single_episode(make_env(NOMINAL), tf.fallback_policy_fn(agent, "random", NOMINAL), SEED)
    b = run_single_episode(make_env(NOMINAL), tf.fallback_policy_fn(agent, "random", NOMINAL), SEED)
    assert a["productivity_tph"] == b["productivity_tph"] and a["wait_share_pct"] == 0.0


def test_repli_inconnu_refuse():
    with pytest.raises(ValueError):
        tf.fallback_policy_fn(TabularPolicy({}), "LP", NOMINAL)


# --- Lanceur ------------------------------------------------------------------------------

def _fake_campaign(root, regimes=tf.REGIMES):
    for regime in regimes:
        for algo in tf.ALGORITHMS:
            for s in TRAIN_SEEDS:
                path = model_file(model_dir(root, algo, regime, s), algo)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()


def test_taches_graines_72_a_101_trois_replis_par_modele(tmp_path):
    _fake_campaign(tmp_path)
    tasks = tf.evaluation_tasks(tmp_path)
    per_regime = 1 + len(tf.ALGORITHMS) * len(TRAIN_SEEDS) * len(tf.FALLBACKS)
    assert len(tasks) == len(tf.REGIMES) * per_regime * 30
    assert {t.seed for t in tasks} == set(EXTENSION_EVAL_SEEDS) == set(range(72, 102))
    assert sum(t.policy == "MTWT" for t in tasks) == 3 * 30


def test_modele_manquant_refuse(tmp_path):
    _fake_campaign(tmp_path, regimes=("nominal", "high_load"))
    with pytest.raises(FileNotFoundError):
        tf.evaluation_tasks(tmp_path)


def test_evaluation_unique(tmp_path):
    (tmp_path / tf.RESULTS_FILE).write_text("x")
    with pytest.raises(FileExistsError):
        tf.evaluate(tmp_path, tmp_path)


def test_evaluation_bout_en_bout_sur_vraies_q_tables(tmp_path):
    """Une graine, régime nominal, Q-tables minimales sauvegardées comme à l'entraînement."""
    pytest.importorskip("memoire_master_rl_logistique.rl.train_q_learning")
    from memoire_master_rl_logistique.rl.train_q_learning import train_q_learning
    from memoire_master_rl_logistique.rl.train_sarsa import train_sarsa
    trainers = {"Q-Learning": train_q_learning, "SARSA": train_sarsa}
    for algo, train in trainers.items():
        for s in TRAIN_SEEDS:
            train(output_dir=str(model_dir(tmp_path, algo, "nominal", s)), seed=s, n_episodes=1,
                  truck_count=NOMINAL.truck_count, shovel_count=NOMINAL.shovel_count,
                  dump_count=NOMINAL.dump_count, episode_minutes=NOMINAL.episode_minutes,
                  breakdown_probability=NOMINAL.breakdown_probability,
                  reward_weights=NOMINAL.reward_weights)
    out = tf.evaluate(tmp_path / "out", tmp_path, workers=1, seeds=[TUNING_SEEDS[1]],
                      regimes=("nominal",))
    results = pd.read_csv(out)
    assert len(results) == 1 + 2 * 5 * 3
    summary = tf.analyze(tmp_path / "out")
    assert len(summary) == 2 * 3
    assert list(summary["fallback"]) == list(tf.FALLBACKS) * 2
    assert summary["default_action_pct"].between(0, 100).all()


# --- Analyse ------------------------------------------------------------------------------

def test_resume_ecarts_apparies_a_l_action_0():
    rows = []
    for seed in (72, 73):
        rows.append({"regime": "nominal", "policy": "MTWT", "fallback": None, "train_seed": None,
                     "seed": seed, "productivity_tph": 4400.0, "specific_fuel_l_per_ton": 0.24,
                     "default_action_pct": 0.0})
        for fb, prod in (("action0", 4000.0), ("MTWT", 4040.0), ("random", 3960.0)):
            for ts in (1, 2):
                rows.append({"regime": "nominal", "policy": "Q-Learning", "fallback": fb,
                             "train_seed": ts, "seed": seed, "productivity_tph": prod,
                             "specific_fuel_l_per_ton": 0.25, "default_action_pct": 0.5 * ts})
    summary = tf.summarise(pd.DataFrame(rows)).set_index("fallback")
    assert np.isnan(summary.loc["action0"].get("productivity_tph_vs_action0_pct", np.nan))
    assert summary.loc["MTWT", "productivity_tph_vs_action0_pct"] == pytest.approx(1.0)
    assert summary.loc["random", "productivity_tph_vs_action0_pct"] == pytest.approx(-1.0)
    assert summary.loc["MTWT", "default_action_pct"] == pytest.approx(0.75)
    assert summary.loc["MTWT", "default_action_pct_max"] == pytest.approx(1.0)
    assert summary.loc["action0", "productivity_vs_mtwt_pct"] == pytest.approx(100 * -400 / 4400)
