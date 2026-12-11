"""Unit tests for Round 5 time-varying in-order uniform delay in InterfaceGapWrapper."""

from __future__ import annotations

import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from tmnf.interface import InterfaceGapConfig, InterfaceGapWrapper  # noqa: E402


class DummyTickEnv(gym.Env):
    """Minimal 100 Hz tick env that echoes applied actions so timing is tested without TMNF-C."""

    def __init__(self):
        self.action_space = gym.spaces.Discrete(12)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.neutral_action = 1
        self.t = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.array([0.0, 0.0], np.float32), {}

    def step(self, action):
        self.t += 1
        return np.array([float(self.t), float(action)], np.float32), 0.0, False, False, {}


def test_uniform_delay_config_validation():
    with pytest.raises(ValueError):
        InterfaceGapConfig(delay_uniform_min_ticks=0)
    with pytest.raises(ValueError):
        InterfaceGapConfig(delay_uniform_min_ticks=10, delay_uniform_max_ticks=5)
    with pytest.raises(ValueError):
        InterfaceGapConfig(action_delay_ticks=5, delay_uniform_min_ticks=0, delay_uniform_max_ticks=15)
    with pytest.raises(ValueError):
        InterfaceGapConfig(jitter_prob=0.5, delay_uniform_min_ticks=0, delay_uniform_max_ticks=15)


def test_uniform_delay_matches_fixed_when_degenerate():
    fixed = InterfaceGapWrapper(DummyTickEnv(), InterfaceGapConfig(hold_ticks=5, action_delay_ticks=13), seed=0)
    unif = InterfaceGapWrapper(
        DummyTickEnv(),
        InterfaceGapConfig(hold_ticks=5, delay_uniform_min_ticks=13, delay_uniform_max_ticks=13),
        seed=0,
    )
    fixed.reset(seed=0)
    unif.reset(seed=0)
    cmds = [4, 3, 5, 4, 7, 1, 3, 5, 4, 4]
    for a in cmds:
        o1, _, _, _, i1 = fixed.step(a)
        o2, _, _, _, i2 = unif.step(a)
        assert i1["applied_actions"] == i2["applied_actions"]
        np.testing.assert_array_equal(o1, o2)


def test_uniform_delay_redraws_and_keeps_commands_in_order():
    hold = 5
    max_ticks = 30
    env = InterfaceGapWrapper(
        DummyTickEnv(),
        InterfaceGapConfig(hold_ticks=hold, delay_uniform_min_ticks=0, delay_uniform_max_ticks=max_ticks),
        seed=42,
    )
    env.reset(seed=42)
    env.env.action_space = gym.spaces.Discrete(200)
    env.action_space = env.env.action_space

    # Independently mirror the exact RNG sequence (one drop check, one uniform draw, one obs-drop check per step)
    ref_rng = np.random.default_rng(42)
    ref_eff = []
    prev_eff = -1

    effective_ticks = []
    applied_seq = []
    for k in range(80):
        _ = ref_rng.random()  # input_drop_prob check
        drawn = int(ref_rng.integers(0, max_ticks + 1))
        _ = ref_rng.random()  # obs_dropout_prob check
        prev_eff = max(k * hold + drawn, prev_eff)
        ref_eff.append(prev_eff)

        cmd_id = 10 + k
        _, _, _, _, info = env.step(cmd_id)
        effective_ticks.append(info["command_effective_tick"])
        applied_seq.extend(info["applied_actions"])

    # 1. Exact agreement with the spec recurrence: effective_k = max(t_k + d_k, effective_{k-1})
    assert effective_ticks == ref_eff
    # 2. Effective ticks are monotonically non-decreasing and vary meaningfully across [0, max_ticks]
    assert all(effective_ticks[i] <= effective_ticks[i + 1] for i in range(len(effective_ticks) - 1))
    realized = [eff - k * hold for k, eff in enumerate(effective_ticks)]
    assert max(realized) - min(realized) >= 15
    assert max(realized) <= max_ticks
    # 3. Applied command IDs (after initial neutral fill) are strictly non-decreasing (never out of order)
    non_neutral = [a for a in applied_seq if a != 1]
    assert len(non_neutral) > 0
    assert all(non_neutral[i] <= non_neutral[i + 1] for i in range(len(non_neutral) - 1))
    # 4. Neutral action applied strictly before the first command's effective tick
    first_eff = effective_ticks[0]
    assert applied_seq[:first_eff] == [1] * first_eff
    assert applied_seq[first_eff] >= 10
