"""Trackmania source env, observation builder and interface-gap target (run with the TMNF-C venv:
PYTHONPATH=code code/external/TMNF-C/build/venv/bin/python -m pytest tests/test_tmnf_env.py).

Needs the pinned TMNF-C checkout built with the local physics mask and an onboarded A01 fixture;
the tests skip otherwise.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

TMNF = ROOT / "code" / "external" / "TMNF-C"
HAVE_TMNF = (TMNF / "build" / "libtmnf_physics.so").is_file() and (TMNF / "oracle" / "tracks" / "A01-Race.tmnftrack").is_file()
pytestmark = pytest.mark.skipif(not HAVE_TMNF, reason="TMNF-C build or A01 fixture missing")

if HAVE_TMNF:
    from tmnf import (  # noqa: E402
        DISCRETE_ACTION_COUNT,
        NEUTRAL_DISCRETE_ACTION,
        ActionHistoryWrapper,
        InterfaceGapConfig,
        InterfaceGapWrapper,
        TmnfRacingEnv,
        discrete_to_keys,
        keys_to_discrete,
    )
    from tmnf.env import _quat_to_matrix  # noqa: E402

GAS, GAS_LEFT, GAS_RIGHT = 4, 3, 5
SCHEDULE = [GAS] * 120 + [GAS_LEFT] * 30 + [GAS_RIGHT] * 30 + [GAS] * 60


@pytest.fixture
def make_env():
    envs = []

    def factory(**kwargs):
        env = TmnfRacingEnv("a01", **kwargs)
        envs.append(env)
        return env

    yield factory
    for env in envs:
        env.close()


def rollout_ticks(env, actions):
    obs, _ = env.reset(seed=0)
    out = [obs]
    for a in actions:
        obs, _, term, trunc, _ = env.step(a)
        out.append(obs)
        if term or trunc:
            break
    return np.array(out)


def test_discrete_keys_roundtrip():
    for a in range(DISCRETE_ACTION_COUNT):
        assert keys_to_discrete(*discrete_to_keys(a)) == a
    assert discrete_to_keys(NEUTRAL_DISCRETE_ACTION) == (False, False, False, False)
    assert discrete_to_keys(GAS) == (False, False, True, False)
    assert discrete_to_keys(GAS_LEFT) == (True, False, True, False)


def test_observation_shapes_and_frame(make_env):
    env = make_env()
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape and np.isfinite(obs).all()
    for _ in range(200):
        obs, _, term, trunc, info = env.step(GAS)
        assert not (term or trunc)
    s = info["state"]
    v_car = _quat_to_matrix(s.rotation).T @ s.linear_velocity
    assert v_car[2] > 20.0 and abs(v_car[0]) < 0.05 * v_car[2]  # forward is car +z, straight-line drive
    sensor = make_env(observation_mode="sensor")
    assert sensor.observation_space.shape[0] < env.observation_space.shape[0]


def test_rotation_matches_tmnf_encoder(make_env):
    torch = pytest.importorskip("torch")
    from tmnf_rl.encoder import quat_inverse_rotate

    env = make_env()
    env.reset(seed=0)
    for _ in range(150):
        _, _, _, _, info = env.step(GAS_LEFT)
    s = info["state"]
    ours = _quat_to_matrix(s.rotation).T @ s.linear_velocity
    theirs = quat_inverse_rotate(torch.tensor(s.rotation, dtype=torch.float64), torch.tensor(s.linear_velocity))
    np.testing.assert_allclose(ours, theirs.numpy(), atol=1e-9)


def test_source_is_deterministic(make_env):
    a = rollout_ticks(make_env(), SCHEDULE)
    b = rollout_ticks(make_env(), SCHEDULE)
    assert np.array_equal(a, b)


def test_lockstep_interface_equals_raw_env(make_env):
    hold = 5
    raw = rollout_ticks(make_env(), [a for a in SCHEDULE[::hold] for _ in range(hold)])
    env = InterfaceGapWrapper(make_env(), InterfaceGapConfig(hold_ticks=hold).lockstep(), seed=0)
    obs, _ = env.reset(seed=0)
    policy_obs = [obs]
    for a in SCHEDULE[::hold]:
        obs, _, term, trunc, info = env.step(a)
        policy_obs.append(obs)
        assert info["applied_actions"] == [a] * hold
    assert np.array_equal(np.array(policy_obs), raw[::hold][: len(policy_obs)])


def test_action_delay_and_neutral_fill(make_env):
    delay, hold = 7, 5
    env = InterfaceGapWrapper(make_env(), InterfaceGapConfig(hold_ticks=hold, action_delay_ticks=delay), seed=0)
    env.reset(seed=0)
    commands = SCHEDULE[::hold][:20]
    applied = []
    for a in commands:
        applied += env.step(a)[4]["applied_actions"]
    expected = [NEUTRAL_DISCRETE_ACTION] * delay + [commands[t // hold] for t in range(len(applied) - delay)]
    assert applied == expected  # sub-policy-step (7-tick) latency, neutral until the first command lands


def test_jitter_is_per_command_and_drops_hold_previous(make_env):
    cfg = InterfaceGapConfig(hold_ticks=5, action_delay_ticks=2, jitter_prob=0.5, jitter_max_ticks=2, input_drop_prob=0.3)
    env = InterfaceGapWrapper(make_env(), cfg, seed=3)
    env.reset(seed=3)
    seen_slips, dropped_cmds, applied = set(), [], []
    commands = [GAS, GAS_LEFT, GAS_RIGHT, GAS, NEUTRAL_DISCRETE_ACTION] * 8
    for k, a in enumerate(commands):
        info = env.step(a)[4]
        seen_slips.add(info["command_slip_ticks"])
        if info["command_dropped"]:
            dropped_cmds.append(k)
        applied += info["applied_actions"]
    assert seen_slips <= {0, 1, 2} and len(seen_slips) > 1
    assert dropped_cmds  # some commands were lost...
    allowed = set(commands) | {NEUTRAL_DISCRETE_ACTION}
    assert set(applied) <= allowed  # ...and nothing that was never commanded is ever applied


def test_observation_delay_and_zoh_dropout(make_env):
    hold, obs_delay = 1, 3
    raw = rollout_ticks(make_env(), SCHEDULE[:60])
    env = InterfaceGapWrapper(make_env(), InterfaceGapConfig(hold_ticks=hold, obs_delay_ticks=obs_delay), seed=0)
    obs, _ = env.reset(seed=0)
    for t, a in enumerate(SCHEDULE[:60], start=1):
        obs, *_ = env.step(a)
        assert np.array_equal(obs, raw[max(0, t - obs_delay)])

    drop = InterfaceGapWrapper(make_env(), InterfaceGapConfig(hold_ticks=1, obs_dropout_prob=0.5), seed=1)
    prev, _ = drop.reset(seed=1)
    repeats = 0
    for a in SCHEDULE[:60]:
        obs, *_ = drop.step(a)
        assert np.any(obs != 0)  # never zero-masked
        repeats += int(np.array_equal(obs, prev))
        prev = obs
    assert repeats > 10  # ZOH repeats the last delivered observation


def test_snapshot_restore_is_exact(make_env):
    env = make_env()
    env.reset(seed=0)
    for a in SCHEDULE[:100]:
        env.step(a)
    snap = env.capture()
    first = [env.step(a)[0] for a in SCHEDULE[100:160]]
    env.reset(seed=0, options={"snapshot": snap})
    second = [env.step(a)[0] for a in SCHEDULE[100:160]]
    assert np.array_equal(np.array(first), np.array(second))


def test_fast_batched_env_matches_per_env_stack():
    """tm_sim.fast_vec (native batched, vectorized builder) == per-env lockstep stack, through an episode end."""
    pytest.importorskip("stable_baselines3")
    sys.path.insert(0, str(ROOT / "tm_sim"))
    from common import make_env as make_tm_env
    from fast_vec import FastTmnfVecEnv

    slow = make_tm_env("a01", seed=0)
    fast = FastTmnfVecEnv("a01", num_envs=2, thread_count=1)
    try:
        o_slow, _ = slow.reset(seed=0)
        o_fast = fast.reset()
        np.testing.assert_allclose(o_fast[0], o_slow, atol=1e-6)
        np.testing.assert_array_equal(o_fast[0], o_fast[1])
        rng = np.random.default_rng(0)
        ends = 0
        for _ in range(2500):  # mostly gas: A01's first wall ends episodes (stuck) well within this
            a = GAS if rng.random() < 0.9 else int(rng.integers(DISCRETE_ACTION_COUNT))
            o_slow, r_slow, term, trunc, info = slow.step(a)
            fast.step_async(np.array([a, a]))
            o_fast, r_fast, done, infos = fast.step_wait()
            assert bool(done[0]) == (term or trunc)
            np.testing.assert_allclose(r_fast[0], r_slow, rtol=2e-3, atol=1e-4)
            if term or trunc:
                ends += 1
                assert infos[0]["termination"] == info["termination"]
                np.testing.assert_allclose(infos[0]["terminal_observation"], o_slow, atol=1e-6)
                o_slow, _ = slow.reset(seed=0)
            np.testing.assert_allclose(o_fast[0], o_slow, atol=1e-6)
        assert ends >= 1
    finally:
        slow.close()
        fast.close()


@pytest.mark.parametrize("delay", [3, 13])
def test_fast_batched_env_delay_matches_interface_gap_wrapper(delay):
    """fast_vec with a fixed per-tick action delay == per-env stack with InterfaceGapWrapper(action_delay_ticks),
    through an episode end that falls inside a hold."""
    pytest.importorskip("stable_baselines3")
    sys.path.insert(0, str(ROOT / "tm_sim"))
    from common import HOLD_TICKS
    from common import make_env as make_tm_env
    from fast_vec import FastTmnfVecEnv

    slow = make_tm_env("a01", cfg=InterfaceGapConfig(hold_ticks=HOLD_TICKS, action_delay_ticks=delay), seed=0)
    fast = FastTmnfVecEnv("a01", num_envs=2, thread_count=1, delay_ticks=(delay, delay))
    try:
        o_slow, _ = slow.reset(seed=0)
        o_fast = fast.reset()
        np.testing.assert_allclose(o_fast[0], o_slow, atol=1e-6)
        rng = np.random.default_rng(1)
        ends = 0
        for _ in range(2500):
            a = GAS if rng.random() < 0.9 else int(rng.integers(DISCRETE_ACTION_COUNT))
            o_slow, r_slow, term, trunc, info = slow.step(a)
            fast.step_async(np.array([a, a]))
            o_fast, r_fast, done, infos = fast.step_wait()
            assert bool(done[0]) == (term or trunc)
            np.testing.assert_allclose(r_fast[0], r_slow, rtol=1e-5, atol=1e-6)
            if term or trunc:
                ends += 1
                assert infos[0]["termination"] == info["termination"]
                assert infos[0]["episode_ticks"] == info["episode_ticks"]
                np.testing.assert_allclose(infos[0]["terminal_observation"], o_slow, atol=1e-6)
                o_slow, _ = slow.reset(seed=0)
            np.testing.assert_allclose(o_fast[0], o_slow, atol=1e-6)
        assert ends >= 1
    finally:
        slow.close()
        fast.close()


def test_live_route_tracker_matches_native_env():
    """tmnf.live.RouteTracker (TMNF-C's race tracker on external car positions, the live-game route block) reproduces
    the native env's progress, lateral offset and half width exactly over a drive. Projection uses only the
    position; the centerline's car-frame rotation is checked against a game capture by
    tm_sim/analysis/live_obs_from_capture.py."""
    from tmnf.env import DEFAULT_TMNF_ROOT, _import_native
    from tmnf.live import RouteTracker

    native = _import_native(DEFAULT_TMNF_ROOT)
    env = native.TmnfVectorEnv(1, track="a01", thread_count=1, action_repeat=1, action_space="discrete",
                               stuck_grace_ticks=100_000, off_track_grace_ticks=100_000)
    tracker = RouteTracker("a01")
    try:
        obs, _ = env.reset(seed=0)
        eye = np.eye(3)
        tracker.reset(eye, obs["vehicle"][0, :3])
        for tick in range(1500):
            a = GAS if tick < 1200 else GAS_LEFT
            obs, _, term, trunc, _ = env.step(np.array([a]))
            if term[0] or trunc[0]:
                break
            tracker.step(eye, obs["vehicle"][0, :3])
            race = obs["race"][0]
            assert np.float32(tracker.state.unwrapped_progress) == race[4]
            assert np.float32(tracker.state.lateral_offset) == race[5]
            assert np.float32(tracker.state.half_width) == race[6]
        assert tick > 500
    finally:
        tracker.close()
        env.close()


def test_action_history_is_commanded_and_outside_delay(make_env):
    inner = InterfaceGapWrapper(make_env(), InterfaceGapConfig(hold_ticks=5, action_delay_ticks=9), seed=0)
    env = ActionHistoryWrapper(inner, history=4)
    obs, _ = env.reset(seed=0)
    base = inner.observation_space.shape[0]
    hist = obs[base:].reshape(4, DISCRETE_ACTION_COUNT)
    assert (hist.argmax(1) == NEUTRAL_DISCRETE_ACTION).all()
    for a in (GAS, GAS_LEFT, GAS_RIGHT):
        obs, *_ = env.step(a)
    hist = obs[base:].reshape(4, DISCRETE_ACTION_COUNT).argmax(1)
    assert hist.tolist() == [NEUTRAL_DISCRETE_ACTION, GAS, GAS_LEFT, GAS_RIGHT]
