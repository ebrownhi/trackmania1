"""Single-environment TMNF-C source env and the observation builder shared with the live-game target.

Time base: one `step` is one 100 Hz physics tick. Policy rate (`ms_per_action`) and interface timing
(delay, jitter, dropout) are layered on top by `tmnf.interface.InterfaceGapWrapper`, so the TMNF-C
source and every target share the same hold semantics and delays can be sub-policy-step.

Actions default to TMNF-C's 12 discrete actions, `action = 3 * longitudinal + steering` with
steering 0/1/2 = left/none/right and longitudinal 0/1/2/3 = coast/gas/brake/gas+brake. They map
one-to-one to the four digital keys that Linesight's Python_Link plugin can send to the live game
(`discrete_to_keys`). Analog steering is available (`action_space="analog"`) but has no live-game path
without extending the plugin.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
from typing import Any

import gymnasium as gym
import numpy as np

DISCRETE_ACTION_COUNT = 12
NEUTRAL_DISCRETE_ACTION = 1  # coast, no steering
TICK_MS = 10

_CODE = Path(__file__).resolve().parents[1]
DEFAULT_TMNF_ROOT = Path(os.environ.get("TMNF_ROOT", _CODE / "external" / "TMNF-C"))


def _import_native(root: Path):
    python_dir = str(root / "python")
    if python_dir not in sys.path:
        sys.path.insert(0, python_dir)
    from tmnf_rl import env as native  # noqa: PLC0415

    return native


def discrete_to_keys(action: int) -> tuple[bool, bool, bool, bool]:
    """Discrete action -> (left, right, accelerate, brake), the live game's four digital keys."""
    if not 0 <= int(action) < DISCRETE_ACTION_COUNT:
        raise ValueError(f"discrete action {action} out of range")
    longitudinal, steering = divmod(int(action), 3)
    return steering == 0, steering == 2, longitudinal in (1, 3), longitudinal in (2, 3)


def keys_to_discrete(left: bool, right: bool, accelerate: bool, brake: bool) -> int:
    if left and right:
        raise ValueError("left and right cannot both be pressed in the discrete set")
    steering = 0 if left else 2 if right else 1
    longitudinal = (1 if accelerate else 0) + (2 if brake else 0)
    return 3 * longitudinal + steering


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """(x, y, z, w) unit quaternion -> rotation matrix (car frame -> world frame)."""
    x, y, z, w = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


@dataclass
class CarState:
    """Canonical car + route state. Both the TMNF-C source and the live game (TMInterface) fill this,
    so the policy observation is built by one function on either side.

    World frame is TrackMania's (y up). `centerline` holds the route lookahead points already expressed
    in the car frame (x, y, z) plus the track half-width at each, at `lookahead_m` distances ahead.
    """

    position: np.ndarray  # (3,) world
    rotation: np.ndarray  # (4,) quaternion x, y, z, w, car -> world
    linear_velocity: np.ndarray  # (3,) world, m/s
    angular_velocity: np.ndarray  # (3,) world, rad/s
    wheel_speed: np.ndarray  # (4,)
    wheel_damper: np.ndarray  # (4,)
    wheel_contact: np.ndarray  # (4,) 0/1
    wheel_sliding: np.ndarray  # (4,) 0/1
    engine_rpm: float
    gear: int
    lateral_offset: float  # m from centerline
    track_half_width: float  # m
    progress: float  # unwrapped route progress fraction
    centerline: np.ndarray  # (8, 4) car-frame x, y, z, half_width
    lookahead_m: np.ndarray = field(default_factory=lambda: np.array(
        [5.0, 10.0, 20.0, 35.0, 55.0, 80.0, 110.0, 150.0], dtype=np.float32))
    race_time_ms: int = 0

    @staticmethod
    def from_tmnf(observations: dict[str, np.ndarray], index: int = 0, race_time_ms: int = 0) -> "CarState":
        v = observations["vehicle"][index]
        race = observations["race"][index]
        return CarState(
            position=np.array(v[0:3], dtype=np.float64),
            rotation=np.array(v[3:7], dtype=np.float64),
            linear_velocity=np.array(v[7:10], dtype=np.float64),
            angular_velocity=np.array(v[10:13], dtype=np.float64),
            wheel_speed=np.array(v[13:17], dtype=np.float64),
            wheel_damper=np.array(v[17:21], dtype=np.float64),
            wheel_contact=np.array(v[21:25], dtype=np.float64),
            wheel_sliding=np.array(v[25:29], dtype=np.float64),
            engine_rpm=float(v[33]),
            gear=int(observations["gear"][index]),
            lateral_offset=float(race[5]),
            track_half_width=float(race[6]),
            progress=float(race[4]),
            centerline=np.array(observations["centerline"][index], dtype=np.float64),
            race_time_ms=int(race_time_ms),
        )


class ObservationBuilder:
    """CarState -> fixed-length float32 policy observation (no action history; see ActionHistoryWrapper).

    mode="exact": full state. mode="sensor": the sensor-limited channel for students: no linear/angular
    velocity, wheel speeds or engine rpm (all of which leak speed), and Gaussian noise of
    `geometry_noise_m` on the centerline lookahead and lateral offset.
    """

    def __init__(self, mode: str = "exact", geometry_noise_m: float = 0.0, seed: int | None = None):
        if mode not in ("exact", "sensor"):
            raise ValueError("mode must be exact or sensor")
        self.mode = mode
        self.geometry_noise_m = float(geometry_noise_m)
        self.rng = np.random.default_rng(seed)
        self.size = len(self.build(self._zero_state()))

    @staticmethod
    def _zero_state() -> CarState:
        z3, z4 = np.zeros(3), np.zeros(4)
        return CarState(z3, np.array([0, 0, 0, 1.0]), z3, z3, z4, z4, z4, z4, 0.0, 0, 0.0, 1.0, 0.0,
                        np.zeros((8, 4)))

    def build(self, s: CarState) -> np.ndarray:
        # Same convention as TMNF-C's encoder (tmnf_rl.encoder.quat_inverse_rotate): world -> car is the
        # inverse of the stored (x, y, z, w) quaternion, the car's forward axis is +z, and the observed
        # attitude feature is the world up vector (0, 1, 0) in the car frame. On TrackMania's quaternion
        # convention an upright car reports up_car ~ (0, -1, 0); it is consistent, which is what matters.
        world_to_car = _quat_to_matrix(s.rotation).T
        up_car = world_to_car @ np.array([0.0, 1.0, 0.0])
        centerline = s.centerline.copy()
        lateral = s.lateral_offset
        if self.geometry_noise_m > 0:
            centerline[:, :3] += self.rng.normal(0.0, self.geometry_noise_m, size=(8, 3))
            lateral += self.rng.normal(0.0, self.geometry_noise_m)
        parts = [up_car]
        if self.mode == "exact":
            parts += [
                world_to_car @ s.linear_velocity / 100.0,
                world_to_car @ s.angular_velocity / 10.0,
                s.wheel_speed / 100.0,
                [s.engine_rpm / 10000.0],
            ]
        parts += [
            s.wheel_contact,
            s.wheel_sliding,
            s.wheel_damper,
            [s.gear / 5.0, lateral / max(s.track_half_width, 1.0), s.track_half_width / 50.0],
            (centerline[:, :3] / s.lookahead_m[:, None]).ravel(),
            centerline[:, 3] / 50.0,
        ]
        return np.concatenate([np.asarray(p, dtype=np.float64).ravel() for p in parts]).astype(np.float32)


class TmnfRacingEnv(gym.Env):
    """One TMNF-C race, stepped one 100 Hz tick at a time.

    Reward is TMNF-C's native progress reward. Episodes end on finish, timeout, off-track, stuck or fall
    (`info["termination"]`). After a terminal step the returned observation is the terminal state; call
    `reset()` before stepping again.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        track: str = "a01",
        *,
        action_space: str = "discrete",
        observation_mode: str = "exact",
        geometry_noise_m: float = 0.0,
        root: str | Path = DEFAULT_TMNF_ROOT,
        stuck_grace_ticks: int = 500,
        off_track_grace_ticks: int = 100,
        stuck_progress_epsilon: float = 0.001,
        seed: int | None = None,
    ):
        super().__init__()
        self.root = Path(root)
        native = _import_native(self.root)
        self._termination_names = native.TERMINATION_NAMES
        self._native = native.TmnfVectorEnv(
            1,
            thread_count=1,
            action_repeat=1,
            action_space=action_space,
            off_track_grace_ticks=off_track_grace_ticks,
            stuck_grace_ticks=stuck_grace_ticks,
            # m of route progress per tick below which a tick counts as stuck. TmnfVectorEnv's default is
            # 0.001; TMNF-C's training recipe uses 0.02. At 0.001 a policy dithering in place at ~1 km/h never
            # triggers "stuck" and runs out the whole race budget (A02 seeds 1-2 at 64 m).
            stuck_progress_epsilon=stuck_progress_epsilon,
            track=track,
            root=self.root,
        )
        self.track = track
        self.action_space_mode = action_space
        self.builder = ObservationBuilder(observation_mode, geometry_noise_m, seed)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.builder.size,), np.float32)
        if action_space == "discrete":
            self.action_space = gym.spaces.Discrete(DISCRETE_ACTION_COUNT)
            self.neutral_action = NEUTRAL_DISCRETE_ACTION
        else:  # steer in [-1, 1], gas and brake thresholded at 0.5
            self.action_space = gym.spaces.Box(np.array([-1, 0, 0], np.float32), np.ones(3, np.float32))
            self.neutral_action = np.zeros(3, np.float32)
        self.route_length = self._native.route_length
        self.max_race_ticks = self._native.max_race_ticks
        self._needs_reset = True
        self.last_state: CarState | None = None

    def _native_action(self, action):
        if self.action_space_mode == "discrete":
            return np.array([int(action)], dtype=np.int32)
        a = np.asarray(action, dtype=np.float32)
        return {
            "steer": np.clip(a[0:1], -1.0, 1.0).astype(np.float32),
            "gas": np.array([a[1] > 0.5], dtype=np.int8),
            "brake": np.array([a[2] > 0.5], dtype=np.int8),
        }

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.builder.rng = np.random.default_rng(seed)
        observations, _ = self._native.reset(seed=0)
        snapshot = (options or {}).get("snapshot")
        if snapshot is not None:  # exact native state captured by `capture()` (training-only snapshot starts)
            observations = self._native.restore([0], [snapshot])
        self._needs_reset = False
        self.last_state = CarState.from_tmnf(observations, 0, int(self._native.race_times_ms[0]))
        return self.builder.build(self.last_state), {"state": self.last_state}

    def step(self, action):
        if self._needs_reset:
            raise RuntimeError("call reset() before step()")
        self._native.step(self._native_action(action))
        terminated = bool(self._native.terminations[0])
        truncated = bool(self._native.truncations[0])
        done = terminated or truncated
        # Native envs autoreset in the same step; the terminal state is in final_observations.
        source = self._native.final_observations if done else self._native.observations
        race_time = int(self._native.race_times_ms[0]) if not done else -1
        self.last_state = CarState.from_tmnf(source, 0, race_time)
        info = {"state": self.last_state}
        if done:
            reason = int(self._native.termination_reasons[0])
            info["termination"] = self._termination_names.get(reason, str(reason))
            info["episode_ticks"] = int(self._native.completed_episode_ticks[0])
            info["finished"] = reason == 1
            self._needs_reset = True
        return self.builder.build(self.last_state), float(self._native.rewards[0]), terminated, truncated, info

    def capture(self) -> bytes:
        """Opaque exact snapshot of the current native state; restore with reset(options={"snapshot": ...})."""
        if self._needs_reset:
            raise RuntimeError("no live episode to capture")
        return self._native.capture([0])[0]

    def close(self):
        if not self._native.closed:
            self._native.close()


class ActionHistoryWrapper(gym.Wrapper):
    """Append the last `history` *commanded* actions to the observation (H2' guardrail: a buffer
    a_{t-H..t-1}, not just a_{t-1}). Wrap it OUTSIDE any interface-delay wrapper: the client knows what
    it sent, not what the plant applied (drone Exp 29: commanded history is the better policy input).
    Discrete actions are one-hot encoded; continuous actions are appended raw.
    """

    def __init__(self, env: gym.Env, history: int = 8):
        super().__init__(env)
        self.history = int(history)
        space = env.action_space
        self._discrete = isinstance(space, gym.spaces.Discrete)
        self._width = int(space.n) if self._discrete else int(np.prod(space.shape))
        base = env.observation_space
        size = base.shape[0] + self.history * self._width
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (size,), np.float32)
        self._buffer = np.zeros((self.history, self._width), np.float32)

    def _encode(self, action) -> np.ndarray:
        if self._discrete:
            out = np.zeros(self._width, np.float32)
            out[int(action)] = 1.0
            return out
        return np.asarray(action, np.float32).ravel()

    def _observe(self, obs):
        return np.concatenate([obs, self._buffer.ravel()]).astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        neutral = getattr(self.env.unwrapped, "neutral_action", None)
        self._buffer[:] = 0.0 if neutral is None else self._encode(neutral)
        return self._observe(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._buffer = np.roll(self._buffer, -1, axis=0)
        self._buffer[-1] = self._encode(action)
        return self._observe(obs), reward, terminated, truncated, info
