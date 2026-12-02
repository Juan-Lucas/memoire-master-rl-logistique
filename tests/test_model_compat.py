"""Chargement des modèles enregistrés sous l'ancien nom du paquet (memoire_master_rl_logistique)."""

import base64
import json
from pathlib import Path
import zipfile

import pytest

from rl_truck_dispatching.rl.model_loading import _LOADERS
from rl_truck_dispatching.rl.time_discount import (
    TimeDiscountReplayBuffer,
    TimeDiscountRolloutBuffer,
    sb3_custom_objects,
)

CAMPAIGN = Path(__file__).resolve().parents[1] / "data" / "results_v2" / "campagne"


def _fake_model(path, **classes):
    data = {key: {":type:": "<class 'abc.ABCMeta'>",
                  ":serialized:": base64.b64encode(payload).decode()}
            for key, payload in classes.items()}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("data", json.dumps(data))
    return path


def test_tampons_par_minute_fournis(tmp_path):
    path = _fake_model(
        tmp_path / "ppo.zip",
        rollout_buffer_class=b"\x8c&memoire_master_rl_logistique.rl.time_discount\x94"
                             b"\x8c\x19TimeDiscountRolloutBuffer\x94",
    )
    assert sb3_custom_objects(path) == {"rollout_buffer_class": TimeDiscountRolloutBuffer}
    path = _fake_model(tmp_path / "dqn.zip",
                       replay_buffer_class=b"\x8c\x18TimeDiscountReplayBuffer\x94")
    assert sb3_custom_objects(tmp_path / "dqn") == {"replay_buffer_class": TimeDiscountReplayBuffer}


def test_tampon_standard_inchange(tmp_path):
    """Les essais antérieurs à l'actualisation par minute gardent le tampon de SB3."""
    path = _fake_model(tmp_path / "ppo.zip",
                       rollout_buffer_class=b"\x8c\x0eRolloutBuffer\x94")
    assert sb3_custom_objects(path) == {}
    assert sb3_custom_objects(_fake_model(tmp_path / "vide.zip")) == {}


@pytest.mark.skipif(not CAMPAIGN.exists(), reason="modèles de la campagne absents (hors git)")
@pytest.mark.parametrize("algo, name", [("PPO", "ppo_mine_agent.zip"), ("DQN", "dqn_mine_agent.zip")])
def test_modeles_de_la_campagne_se_chargent(algo, name):
    paths = sorted(CAMPAIGN.glob(f"*/{name}"))
    assert paths
    model = _LOADERS[algo][1](paths[0])
    buffer = model.rollout_buffer_class if algo == "PPO" else model.replay_buffer_class
    assert buffer in (TimeDiscountRolloutBuffer, TimeDiscountReplayBuffer)
