"""Variantes du simulateur pour l'analyse de sensibilité (M2 du rapport du 17/11/2026).

Une variante change un paramètre physique de la mine : durées de chargement et de
déversement, vitesses, pente des retours à vide, usure des pistes. La variante nominale
(``NOMINAL_VARIANT``) laisse le simulateur exactement tel qu'il est : c'est celle de toute
la campagne. Le carburant a ses propres paramètres (``fuel_model.FuelParams``).
"""

from __future__ import annotations

from dataclasses import dataclass

# Probabilité, à chaque passage sur une piste, qu'elle perde 0,02 d'état (plancher 0,6).
ROAD_WEAR_PROBABILITY = 0.05


@dataclass(frozen=True)
class SimulationVariant:
    """Facteurs appliqués au simulateur nominal.

    - ``load_time_scale``, ``unload_time_scale`` : moyenne et écart type des durées de
      chargement et de déversement (coefficient de variation inchangé) ;
    - ``speed_scale`` : vitesses de base, à vide et chargé ;
    - ``flat_returns`` : retours à vide verse → pelle sans pente (au lieu d'une montée de
      2 à 5 %), borne entre les montées du modèle et les descentes d'une mine réelle ;
    - ``road_wear_probability`` : usure des pistes à chaque passage ;
    - ``shovel_outages`` : pannes de pelle pendant le poste (M3), triplets
      (indice de la pelle, début, fin) en minutes. Aucun chargement ne commence pendant la
      panne ; un chargement commencé avant se termine. Les politiques et l'observation ne
      la voient qu'une fois commencée, avec sa fin (durée de réparation annoncée).
    - ``dump_outages`` : pannes de verse (M3), triplets (indice de la verse, début, fin),
      mêmes règles : aucun déversement ne commence pendant la panne, connue à son début.
    - ``road_closures`` : fermetures de piste (M3), quadruplets (nœud de départ, nœud
      d'arrivée, début, fin) ; une arête par sens. Un trajet commencé pendant la fermeture
      prend le plus court chemin restant ; un trajet commencé avant garde son chemin.
    - ``breakdown_reference_min`` : pannes de camion fonction du temps de fonctionnement
      (B3 du rapport complémentaire) au lieu d'une probabilité fixe par cycle. La
      probabilité ``p`` du régime vaut pour un cycle de cette durée active (trajets,
      chargement, déversement, sans les files) ; un cycle de durée active ``a`` tombe en panne
      avec la probabilité 1 − (1 − p)^(a / référence), soit un taux par minute de
      fonctionnement constant. ``None`` : probabilité par cycle, comme dans la campagne.
    - ``estimated_forecast`` : attentes prévues calculées comme par un système de gestion
      de flotte (B5 du rapport complémentaire) : seuls les événements déjà survenus
      (départs, arrivées, débuts de service) et les durées moyennes sont utilisés, jamais une
      durée tirée mais pas encore écoulée. ``False`` : prévision de la campagne, qui utilise
      les heures d'arrivée et les fins de service déjà tirées.
    """

    load_time_scale: float = 1.0
    unload_time_scale: float = 1.0
    speed_scale: float = 1.0
    flat_returns: bool = False
    road_wear_probability: float = ROAD_WEAR_PROBABILITY
    shovel_outages: tuple[tuple[int, float, float], ...] = ()
    dump_outages: tuple[tuple[int, float, float], ...] = ()
    road_closures: tuple[tuple[str, str, float, float], ...] = ()
    breakdown_reference_min: float | None = None
    estimated_forecast: bool = False

    def __post_init__(self) -> None:
        for name in ("load_time_scale", "unload_time_scale", "speed_scale"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} doit être > 0 : {getattr(self, name)}")
        if not 0.0 <= self.road_wear_probability <= 1.0:
            raise ValueError(f"road_wear_probability hors de [0, 1] : {self.road_wear_probability}")
        for shovel, start, end in self.shovel_outages:
            if shovel < 0 or not 0.0 <= start < end:
                raise ValueError(f"Panne de pelle invalide : {(shovel, start, end)}")
        for dump, start, end in self.dump_outages:
            if dump < 0 or not 0.0 <= start < end:
                raise ValueError(f"Panne de verse invalide : {(dump, start, end)}")
        if self.breakdown_reference_min is not None and self.breakdown_reference_min <= 0:
            raise ValueError(f"Durée de référence des pannes > 0 attendue : {self.breakdown_reference_min}")
        for src, dst, start, end in self.road_closures:
            if src == dst or not 0.0 <= start < end:
                raise ValueError(f"Fermeture de piste invalide : {(src, dst, start, end)}")

    def shovel_ready_at(self, shovel: int, time_min: float, now: float | None = None) -> float:
        """Première heure ≥ ``time_min`` où la pelle ``shovel`` peut commencer un chargement.

        ``now`` : heure de la prévision. Une panne qui n'a pas encore commencé à cette heure
        est inconnue et ignorée (``None`` : toutes les pannes, celles du simulateur)."""
        return _ready_at(self.shovel_outages, shovel, time_min, now)

    def dump_ready_at(self, dump: int, time_min: float, now: float | None = None) -> float:
        """Comme ``shovel_ready_at``, pour un déversement à la verse ``dump``."""
        return _ready_at(self.dump_outages, dump, time_min, now)

    def closed_edges(self, time_min: float) -> frozenset[tuple[str, str]]:
        """Arêtes fermées à l'heure ``time_min``."""
        return frozenset((src, dst) for src, dst, start, end in self.road_closures
                         if start <= time_min < end)


def _ready_at(outages: tuple[tuple[int, float, float], ...], resource: int, time_min: float,
              now: float | None) -> float:
    """Première heure ≥ ``time_min`` hors des pannes de ``resource`` connues à ``now``."""
    for r, start, end in sorted(outages, key=lambda o: o[1]):
        if r == resource and (now is None or now >= start) and start <= time_min < end:
            time_min = end
    return time_min


NOMINAL_VARIANT = SimulationVariant()
