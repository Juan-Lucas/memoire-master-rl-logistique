"""Entraînement de l'agent DQN (Stable-Baselines3, MLP [128, 128], ReLU).

DQN remplace la Q-table par un réseau qui approxime Q(s, a), avec tampon de
rejeu et réseau cible.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import time

from stable_baselines3 import DQN
from stable_baselines3.common.logger import configure

from memoire_master_rl_logistique.config import hyperparameters
from memoire_master_rl_logistique.rl.agent_variants import AgentVariant, DoubleDQN
from memoire_master_rl_logistique.rl.callbacks import KPILoggerCallback
from memoire_master_rl_logistique.rl.checkpoints import (
    DEFAULT_CHECKPOINT_FREQ,
    CheckpointCallback,
    clear_checkpoint,
    prepare_checkpoint,
    resume_sb3,
    training_signature,
)
from memoire_master_rl_logistique.rl.env_factory import (
    make_training_vec_env,
    reseed_training_vec_env,
)
from memoire_master_rl_logistique.rl.model_metadata import (
    EnvConfig,
    build_metadata,
    write_metadata,
)
from memoire_master_rl_logistique.rl.model_paths import RESULTS_DIR, ensure_new_model, model_dir
from memoire_master_rl_logistique.rl.train_ppo import _variant_fields
from memoire_master_rl_logistique.rl.time_discount import (
    REFERENCE_DECISION_INTERVAL_MIN,
    TimeDiscountReplayBuffer,
    per_minute_gamma,
)
from memoire_master_rl_logistique.seeds import TRAIN_SEEDS


def train_dqn(
    total_timesteps: int = 2_000_000,
    seed: int = TRAIN_SEEDS[0],
    truck_count: int = 12,
    shovel_count: int = 3,
    dump_count: int = 2,
    episode_minutes: float = 480.0,
    breakdown_probability: float = 0.02,
    reward_weights: tuple[float, ...] = (1.0, 0.1, 0.05, 0.3),
    output_dir: str = str(model_dir(RESULTS_DIR, "DQN", "nominal", TRAIN_SEEDS[0])),
    log_freq: int = 1000,
    overwrite: bool = False,
    learning_rate: float | None = None,
    exploration_fraction: float | None = None,
    time_discount: bool | None = None,
    progress_bar: bool = True,
    checkpoint_freq: int | None = DEFAULT_CHECKPOINT_FREQ,
    resume: bool = False,
    agent_variant: AgentVariant | None = None,
    fuel_cost_scale_l: float | None = None,
) -> DQN:
    """Entraîne un agent DQN et l'enregistre dans ``output_dir``.

    ε décroît de 1,0 à 0,02 sur les ``exploration_fraction`` premiers pas (30 % par défaut).
    Hyperparamètres lus dans ``configs/dqn_hyperparameters.yaml`` (T28) ;
    ``learning_rate`` et ``exploration_fraction``, s'ils sont donnés, remplacent ceux du
    fichier (balayage de T25 bis). Les valeurs utilisées sont écrites dans ``metadata.json``.

    ``checkpoint_freq`` et ``resume`` : sauvegarde en cours d'entraînement (mémoire de rejeu
    comprise) et reprise, comme pour PPO (voir ``rl/checkpoints.py``).

    ``time_discount`` : actualisation par minute (``rl/time_discount.py``) : la mémoire de
    rejeu garde γ_min^Δt de chaque transition, utilisé dans la cible à la place de γ.

    ``agent_variant`` et ``fuel_cost_scale_l`` : variante réentraînée après la campagne
    (``rl/agent_variants.py``) ; ``double_q`` entraîne un ``DoubleDQN``.
    """
    if agent_variant is not None and agent_variant.fuel_in_reward and fuel_cost_scale_l is None:
        raise ValueError("Variante carburant : fuel_cost_scale_l manquant.")
    model_class = DoubleDQN if agent_variant is not None and agent_variant.double_q else DQN
    params = hyperparameters("DQN", learning_rate=learning_rate,
                             exploration_fraction=exploration_fraction,
                             time_discount=time_discount)
    per_minute = params.pop("time_discount")
    # Intervalle de référence : 1,89 min, sauf variante T4.
    interval = ((agent_variant.reference_interval_min if agent_variant is not None else None)
                or REFERENCE_DECISION_INTERVAL_MIN)
    gamma_min = per_minute_gamma(params["gamma"], interval) if per_minute else None
    out_path = Path(output_dir)
    ensure_new_model(out_path / "dqn_mine_agent", overwrite)
    folder = prepare_checkpoint(out_path, resume, overwrite)
    out_path.mkdir(parents=True, exist_ok=True)

    env_config = EnvConfig(truck_count, shovel_count, dump_count, episode_minutes,
                           breakdown_probability, reward_weights)
    signature = training_signature(algorithm="DQN", seed=seed, total_timesteps=total_timesteps,
                                   time_discount=per_minute, params=params,
                                   env=asdict(env_config),
                                   **_variant_fields(agent_variant, fuel_cost_scale_l))
    env = make_training_vec_env(
        seed,
        truck_count=truck_count, shovel_count=shovel_count, dump_count=dump_count,
        episode_minutes=episode_minutes, breakdown_probability=breakdown_probability,
        reward_weights=reward_weights, agent_variant=agent_variant,
        fuel_cost_scale_l=fuel_cost_scale_l,
    )

    kpi_callback = KPILoggerCallback(
        log_path=out_path / "training_kpis.csv",
        log_freq=log_freq,
        verbose=1,
    )

    if resume:
        model, env, state = resume_sb3(model_class, out_path, env, signature, seed, kpi_callback)
        resumed_from, elapsed_before = state["resumed_from_timesteps"], state["elapsed_s"]
        log_dir = out_path / "sb3_logs" / f"reprise_{model.num_timesteps}"
        print(f"Reprise de l'entraînement DQN à {model.num_timesteps} pas...")
    else:
        model = model_class(
            policy="MlpPolicy",
            env=env,
            policy_kwargs={"net_arch": params["net_arch"]},
            **{k: v for k, v in params.items() if k != "net_arch"},
            verbose=1,
            seed=seed,
            tensorboard_log=None,  # métriques écrites en CSV dans sb3_logs/
            **({"replay_buffer_class": TimeDiscountReplayBuffer,
                "replay_buffer_kwargs": {"gamma_per_minute": gamma_min}} if per_minute else {}),
        )

        # Stable-Baselines3 ré-ensemence l'environnement avec la graine du modèle
        # (set_random_seed → env.seed(seed)) : sans cette ligne, le premier épisode
        # utiliserait la graine ``seed`` elle-même, et non seed × 10⁶ (T26, vu par test_seeds).
        reseed_training_vec_env(env, seed)
        resumed_from, elapsed_before = [], 0.0
        log_dir = out_path / "sb3_logs"
        print(f"Début de l'entraînement DQN ({total_timesteps} steps)...")

    callbacks = [kpi_callback]
    if checkpoint_freq:
        callbacks.append(CheckpointCallback(folder, checkpoint_freq, kpi_callback, signature,
                                            elapsed_before, resumed_from))
    model.set_logger(configure(str(log_dir), ["csv"]))

    start = time.perf_counter()
    model.learn(
        total_timesteps=total_timesteps - model.num_timesteps,
        callback=callbacks,
        progress_bar=progress_bar,
        reset_num_timesteps=not resume,
    )

    model_path = out_path / "dqn_mine_agent"
    model.save(str(model_path))
    write_metadata(out_path, build_metadata(
        "DQN",
        env_config,
        observation_size=env.observation_space.shape[0],
        training_time_s=elapsed_before + time.perf_counter() - start,
        seed=seed,
        training={"total_timesteps": total_timesteps, **params, "time_discount": per_minute,
                  **({"gamma_per_minute": gamma_min} if per_minute else {}),
                  **({"resumed_from_timesteps": resumed_from} if resumed_from else {}),
                  **_variant_fields(agent_variant, fuel_cost_scale_l)},
    ))
    clear_checkpoint(out_path)
    print(f"Modèle DQN sauvegardé : {model_path}")

    env.close()
    return model


def main() -> None:
    """Point d'entrée pour l'entraînement DQN."""
    # Régime nominal ; hyperparamètres de configs/ (T28).
    train_dqn(seed=TRAIN_SEEDS[0])


if __name__ == "__main__":
    main()
