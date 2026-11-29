"""Trackmania branch: TMNF-C source environment, shared observation builder and interface-gap targets.

Kept separate from `code/sims` (drone) so it imports without MuJoCo/PyBullet. Needs the pinned TMNF-C
checkout in `code/external/TMNF-C` built with the local physics mask and at least one onboarded track.
"""

from .env import (
    DISCRETE_ACTION_COUNT,
    NEUTRAL_DISCRETE_ACTION,
    ActionHistoryWrapper,
    CarState,
    ObservationBuilder,
    TmnfRacingEnv,
    discrete_to_keys,
    keys_to_discrete,
)
from .interface import InterfaceGapConfig, InterfaceGapWrapper

__all__ = [
    "DISCRETE_ACTION_COUNT",
    "NEUTRAL_DISCRETE_ACTION",
    "ActionHistoryWrapper",
    "CarState",
    "InterfaceGapConfig",
    "InterfaceGapWrapper",
    "ObservationBuilder",
    "TmnfRacingEnv",
    "discrete_to_keys",
    "keys_to_discrete",
]
