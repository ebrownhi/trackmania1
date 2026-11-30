# Trackmania Sim: Environment, Observations and Targets

As of 2026-11-29. Code in `code/tmnf/`, tests in `tests/test_tmnf_env.py`. Machine setup:
`docs/WINDOWS_ARM_TRACKMANIA_SETUP.md`.

## Two physics targets

| Target | Physics gap | Where |
| --- | --- | --- |
| **Intended physics** | Δf ≡ 0: TMNF-C is tick-exact with TrackMania on x86 | TMNF-C wrapped in `InterfaceGapWrapper` (any machine); live game on an x86 PC |
| **ARM physics** | Small, deterministic: Prism ignores x87 precision control, so the live game's rounding differs from real TrackMania | Live game on the Windows-on-ARM laptop |

The ARM target gives H4 a middle case between the drone (large Δf) and intended Trackmania (Δf ≡ 0):
the residual pipeline should find a small nonzero dynamics residual. Its size is fixed, so it is one
condition, not a sweep. Tracks captured on ARM register as `pending` (known-diverging references); their
static fixtures (track, route, vehicle) come from game memory and do not depend on FPU rounding.

## Source environment (`tmnf.TmnfRacingEnv`)

- One `step` is one 100 Hz TMNF-C tick on one native env (`TmnfVectorEnv`, ~66k ticks/s single-env).
  Reward, termination (finish, timeout, off-track, stuck, fell) and the route come from TMNF-C.
- **Actions:** TMNF-C's 12 discrete actions, `3 * longitudinal + steering` (steering left/none/right;
  longitudinal coast/gas/brake/both). They map one-to-one to the live game's four digital keys
  (`discrete_to_keys`), the only inputs Linesight's Python_Link plugin carries. Analog steer
  (`action_space="analog"`) has no live-game path without extending the plugin.
- **Tracks:** A01-Race, A02-Race, A03-Race (held out), onboarded with `tools/onboard_track.py`.

## Shared observation builder (`tmnf.CarState`, `tmnf.ObservationBuilder`)

Both sides fill a canonical `CarState` (TMNF-C: `CarState.from_tmnf`; live game: to be written from
TMInterface `SimStateData` plus the route), and one function builds the policy vector:

- world up vector, linear and angular velocity in the car frame (TMNF-C encoder convention, forward = +z);
- wheel speed, contact, sliding, damper; gear and rpm; lateral offset / half-width; half-width;
- 8 centerline lookahead points (5–150 m) in the car frame, scaled by distance, plus half-widths.

`mode="sensor"` (students) drops linear/angular velocity, wheel speeds and rpm, and adds Gaussian noise
to the lookahead geometry and lateral offset. The live-game side must match TMNF-C in paused lockstep
(gap-ladder rung (a)); TMInterface stores rotation as a 3x3 matrix, so the conversion is the first check.

`ActionHistoryWrapper` appends the last H *commanded* actions (one-hot). Wrap it outside the interface
wrapper: the client knows what it sent, not what the plant applied.

## Interface-gap target (`tmnf.InterfaceGapWrapper`)

Policy-rate env over the tick env. All timing is in 10 ms ticks: `hold_ticks` (ms_per_action / 10),
`action_delay_ticks` (sub-policy-step latency allowed), per-command `jitter_prob` / `jitter_max_ticks`,
`input_drop_prob` (lost command, previous stays in effect), `obs_delay_ticks`, `obs_dropout_prob` (ZOH,
never zeros) and `steer_noise_std` (analog only). The plant applies the neutral action until the first
command lands. With every gap at zero it is exact lockstep (tested), so the source uses the same wrapper.

### Why not `code/sims` `AsyncWallClockTargetWrapper`

Checked on A01 with `code/tmnf/eval_async_wrapper.py`. Zero-gap lockstep is exact, but with its default
config:

- Gaussian noise on the action value corrupts discrete indices: "gas straight" (4) ran as "gas + left"
  (3) on 286 of 500 ticks, and 33 ticks ran actions never commanded;
- the FIFO is pre-filled with action 0 (= left + coast), not neutral;
- delay and jitter are counted in wrapper steps (latency quantized to the policy period; jitter per
  step, not per command), and its inference slip compares against the tick, not the policy period.

The drone wrapper is unchanged; Trackmania uses `InterfaceGapWrapper`.

## Results so far

TM Exp 1 (nominal PPO) and TM Exp 2 (interface-gap ladder) results, and how they compare with the drone, are in
`docs/TRACKMANIA_VS_DRONE.md`. Short version: with the fast trainer (`tm_sim/fast_vec.py`), 20M decisions and the
2 cm stuck rule, 6 of 6 seeds learn a finishing policy (A01 24.84–27.2 s, A02 15.90–19.21 s). Across 7 policies the
sampled finish rate stays ≥ 0.92 up to 100 ms of action delay, then degrades, faster on A01. Use `stuck_progress_epsilon=0.02` (TMNF-C's recipe) for
training; the 1 mm library default lets policies dither in place without being cut off.

## Next

- Live-game target: a `CarState` builder from TMInterface (rotation-matrix conversion, route lookahead in
  Python), checked against TMNF-C at gap-ladder rung (a).
- Nominal PPO on A01/A02 at a 50 ms policy period with the action history, then the replay pre-check and
  the Exp 2/3/4b/6 equivalents.
