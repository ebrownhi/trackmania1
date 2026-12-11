"""Interface-gap target for TMNF-C: tick-level command latency, jitter, input loss, observation delay and
ZOH dropout around a tick-stepped env (`TmnfRacingEnv`), exposing a policy-rate env.

Replaces code/sims' AsyncWallClockTargetWrapper for Trackmania (see code/tmnf/eval_async_wrapper.py):
that wrapper perturbs discrete action indices with Gaussian noise, fills its FIFO with action 0 (= left),
counts delay and jitter in wrapper steps, and applies jitter per tick rather than per command.

Timing model (all in 10 ms ticks; the policy acts every `hold_ticks`):
  - Fixed + optional small-slip mode (default): command k issued at tick t_k = k * hold_ticks takes effect
    at t_k + action_delay_ticks + slip_k, slip_k ~ jitter (0 or 1..jitter_max_ticks with probability
    jitter_prob).
  - Time-varying in-order uniform delay mode (`delay_uniform_min_ticks` / `delay_uniform_max_ticks`): each
    decision k redraws d_k ~ Uniform{min..max} ticks and applies in order at
    t_eff(k) = max(t_k + d_k, t_eff(k-1)).
  - At each tick the plant applies the most recently issued command that has taken effect (ZOH); before
    the first command takes effect it applies the env's neutral action.
  - A command is lost with probability input_drop_prob (the previous command stays in effect).
  - The policy observes the state from obs_delay_ticks ticks ago; with probability obs_dropout_prob the
    observation packet is lost and the previous delivered observation is repeated (Lemma 1.1: ZOH, never
    zeros).
  - Analog steer gets Gaussian noise steer_noise_std; discrete indices are never perturbed.
With every gap at zero this is exact lockstep, so the TMNF-C source uses the same wrapper (identical
hold semantics) and the paused/lockstep sanity rung is `InterfaceGapConfig(hold_ticks=..)`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace

import gymnasium as gym
import numpy as np


@dataclass(frozen=True)
class InterfaceGapConfig:
    hold_ticks: int = 5  # ms_per_action / 10; Linesight uses 50 ms
    action_delay_ticks: int = 0
    jitter_prob: float = 0.0
    jitter_max_ticks: int = 1
    delay_uniform_min_ticks: int | None = None
    delay_uniform_max_ticks: int | None = None
    input_drop_prob: float = 0.0
    obs_delay_ticks: int = 0
    obs_dropout_prob: float = 0.0
    steer_noise_std: float = 0.0

    def __post_init__(self):
        if self.hold_ticks < 1 or self.action_delay_ticks < 0 or self.obs_delay_ticks < 0 or self.jitter_max_ticks < 1:
            raise ValueError("hold_ticks >= 1, delays >= 0, jitter_max_ticks >= 1")
        for name in ("jitter_prob", "input_drop_prob", "obs_dropout_prob"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be a probability")
        umin, umax = self.delay_uniform_min_ticks, self.delay_uniform_max_ticks
        if (umin is None) != (umax is None):
            raise ValueError("delay_uniform_min_ticks and delay_uniform_max_ticks must both be set or both None")
        if umin is not None:
            if umin < 0 or umax < umin:
                raise ValueError("require 0 <= delay_uniform_min_ticks <= delay_uniform_max_ticks")
            if self.action_delay_ticks != 0 or self.jitter_prob != 0.0:
                raise ValueError("uniform per-decision delay cannot be combined with action_delay_ticks or jitter_prob")

    @property
    def ms_per_action(self) -> int:
        return 10 * self.hold_ticks

    def lockstep(self) -> "InterfaceGapConfig":
        """Same policy rate, every gap removed (the d = 0 sanity rung / the source)."""
        return InterfaceGapConfig(hold_ticks=self.hold_ticks)

    def with_(self, **changes) -> "InterfaceGapConfig":
        return replace(self, **changes)


class InterfaceGapWrapper(gym.Wrapper):
    """Policy-rate env over a tick-rate env (one base `step` = one 10 ms tick)."""

    def __init__(self, env: gym.Env, cfg: InterfaceGapConfig | None = None, seed: int | None = None):
        super().__init__(env)
        self.cfg = cfg or InterfaceGapConfig()
        self.rng = np.random.default_rng(seed)
        self._discrete = isinstance(env.action_space, gym.spaces.Discrete)
        self.neutral_action = getattr(env.unwrapped, "neutral_action", None)
        if self.neutral_action is None:
            raise ValueError("base env must define neutral_action")

    # -- episode state --------------------------------------------------------------------------
    def _start(self, obs):
        self.tick = 0
        self.commands_issued = 0
        self.pending: deque[tuple[int, object]] = deque()  # (effective tick, action), issue order
        self._last_effective_tick = -1
        self.active = self.neutral_action
        horizon = self.cfg.obs_delay_ticks + 1
        self.obs_history: deque[np.ndarray] = deque([obs] * horizon, maxlen=horizon)
        self.delivered = obs

    def reset(self, *, seed: int | None = None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        obs, info = self.env.reset(seed=seed, options=options)
        self._start(np.asarray(obs, np.float32))
        return self.delivered.copy(), info

    # -- policy step ----------------------------------------------------------------------------
    def _perturb(self, action):
        if self._discrete or self.cfg.steer_noise_std <= 0:
            return action
        a = np.array(action, np.float32, copy=True)
        a[0] = np.clip(a[0] + self.rng.normal(0.0, self.cfg.steer_noise_std), -1.0, 1.0)
        return a

    def step(self, action):
        cfg = self.cfg
        dropped = self.rng.random() < cfg.input_drop_prob
        if cfg.delay_uniform_min_ticks is not None:
            drawn = int(self.rng.integers(cfg.delay_uniform_min_ticks, cfg.delay_uniform_max_ticks + 1))
            effective = max(self.tick + drawn, self._last_effective_tick)
            slip = effective - self.tick  # realized delay in ticks (after in-order clamping)
            if not dropped:
                self._last_effective_tick = effective
                self.pending.append((effective, self._perturb(action)))
        else:
            slip = int(self.rng.integers(1, cfg.jitter_max_ticks + 1)) if self.rng.random() < cfg.jitter_prob else 0
            effective = self.tick + cfg.action_delay_ticks + slip
            if not dropped:
                self.pending.append((effective, self._perturb(action)))
        self.commands_issued += 1

        total_reward, applied, terminated, truncated, info = 0.0, [], False, False, {}
        for _ in range(cfg.hold_ticks):
            # The newest command that has taken effect wins; older ones still pending are superseded.
            while self.pending and self.pending[0][0] <= self.tick:
                _, self.active = self.pending.popleft()
                # if a later-issued command is also effective, keep draining to it
            applied.append(self.active)
            obs, reward, terminated, truncated, info = self.env.step(self.active)
            self.tick += 1
            total_reward += float(reward)
            self.obs_history.append(np.asarray(obs, np.float32))
            if terminated or truncated:
                break

        if terminated or truncated:
            self.delivered = self.obs_history[-1]  # the episode is over; report its true end state
        elif self.rng.random() >= cfg.obs_dropout_prob:
            self.delivered = self.obs_history[0]  # state from obs_delay_ticks ago
        info = dict(info)
        info.update(
            commanded_action=action,
            applied_actions=applied,
            command_dropped=dropped,
            command_slip_ticks=slip,
            command_effective_tick=effective,
            ticks=self.tick,
        )
        return self.delivered.copy(), total_reward, terminated, truncated, info
