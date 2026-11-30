"""Live-game side of the CarState contract: build the policy observation from TMInterface game state.

The vehicle block (position, attitude, velocities, wheels, engine) is read directly from the game's simulation state.
The route block (progress, lateral offset, half width, centerline lookahead) is computed by TMNF-C's own race tracker
(`TmnfRace_Reset` / `TmnfRace_Step` in `libtmnf_physics.so`, called through ctypes) on the game's car transform,
so it is the same code that produced the training observations. Trigger contacts are passed as zero: they only gate
checkpoints and the finish, which the game reports itself, and never change progress, lateral offset or the
centerline on a single-lap track. The lookahead sampling is a float32 port of `centerline_sample_at` and the
car-frame transform of `write_rl_observation` (`src/vec_env.c`).

`tests/test_tmnf_env.py::test_live_route_tracker_matches_native_env` checks the tracker against the native env over
an episode; `tm_sim/analysis/live_obs_from_capture.py` checks the full CarState against a game capture.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from .env import DEFAULT_TMNF_ROOT, CarState

LOOKAHEAD_M = np.array([5.0, 10.0, 20.0, 35.0, 55.0, 80.0, 110.0, 150.0], dtype=np.float32)


class GmIso4(ctypes.Structure):
    _fields_ = [("m", ctypes.c_float * 9), ("t", ctypes.c_float * 3)]


class TmnfRaceState(ctypes.Structure):
    _fields_ = [
        ("visited_checkpoints", ctypes.c_uint64), ("trigger_contacts", ctypes.c_uint64),
        ("visited_count", ctypes.c_uint32), ("completed_laps", ctypes.c_uint32),
        ("passed_race_checkpoints", ctypes.c_uint32), ("elapsed_ticks", ctypes.c_uint32),
        ("finish_time_ms", ctypes.c_uint32), ("projection_segment", ctypes.c_uint32),
        ("centerline_segment", ctypes.c_uint32), ("off_track_ticks", ctypes.c_uint32),
        ("stuck_ticks", ctypes.c_uint32),
        ("arc_length", ctypes.c_float), ("lateral_offset", ctypes.c_float), ("half_width", ctypes.c_float),
        ("corridor_lateral", ctypes.c_float), ("corridor_vertical", ctypes.c_float),
        ("unwrapped_progress", ctypes.c_float), ("best_progress", ctypes.c_float),
        ("previous_progress", ctypes.c_float),
        ("previous_car_transform", GmIso4), ("respawn_location", GmIso4),
        ("finished", ctypes.c_uint8), ("outside_corridor", ctypes.c_uint8), ("respawn_available", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 1),
    ]


class TmnfRaceStepResult(ctypes.Structure):
    _fields_ = [("checkpoint_accepted", ctypes.c_uint8), ("checkpoint_repeated", ctypes.c_uint8),
                ("lap_completed", ctypes.c_uint8), ("finished", ctypes.c_uint8),
                ("checkpoint_index", ctypes.c_uint32), ("race_time_ms", ctypes.c_uint32)]


class RefPoint(ctypes.Structure):
    _fields_ = [("position", ctypes.c_float * 3), ("arc_length", ctypes.c_float), ("half_width", ctypes.c_float),
                ("leg_index", ctypes.c_uint32)]


_LIB = None


def _lib(root: Path):
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(Path(root) / "build" / "libtmnf_physics.so"))
        lib.TmnfRoute_Load.restype = ctypes.c_void_p
        lib.TmnfRoute_Load.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.TmnfRoute_Unload.argtypes = [ctypes.c_void_p]
        lib.TmnfRoute_GetReferencePointCount.restype = ctypes.c_uint32
        lib.TmnfRoute_GetReferencePointCount.argtypes = [ctypes.c_void_p]
        lib.TmnfRoute_GetReferencePoints.restype = ctypes.POINTER(RefPoint)
        lib.TmnfRoute_GetReferencePoints.argtypes = [ctypes.c_void_p]
        lib.TmnfRoute_GetReferenceLength.restype = ctypes.c_float
        lib.TmnfRoute_GetReferenceLength.argtypes = [ctypes.c_void_p]
        lib.TmnfRace_Reset.argtypes = [ctypes.c_void_p, ctypes.POINTER(TmnfRaceState), ctypes.POINTER(GmIso4)]
        lib.TmnfRace_Step.restype = TmnfRaceStepResult
        lib.TmnfRace_Step.argtypes = [ctypes.c_void_p, ctypes.POINTER(TmnfRaceState), ctypes.c_uint64,
                                      ctypes.POINTER(GmIso4)]
        _LIB = lib
    return _LIB


def _iso(rotation_rows: np.ndarray, position: np.ndarray) -> GmIso4:
    iso = GmIso4()
    iso.m[:] = [float(x) for x in np.asarray(rotation_rows, np.float32).ravel()]
    iso.t[:] = [float(x) for x in np.asarray(position, np.float32).ravel()]
    return iso


class RouteTracker:
    """TMNF-C's race tracker on externally supplied car transforms (row-major 3x3 rotation, as the game stores it)."""

    def __init__(self, track: str = "a02", root: Path = DEFAULT_TMNF_ROOT):
        import sys

        sys.path.insert(0, str(Path(root) / "python"))
        from tmnf_rl.tracks import track_spec

        spec = track_spec(track, Path(root))
        self.lib = _lib(root)
        self.route = self.lib.TmnfRoute_Load(str(spec.route_path(Path(root))).encode(), bytes.fromhex(spec.sha256))
        if not self.route:
            raise RuntimeError(f"TmnfRoute_Load failed for {track}")
        n = self.lib.TmnfRoute_GetReferencePointCount(self.route)
        pts = self.lib.TmnfRoute_GetReferencePoints(self.route)
        self.points = np.array([list(pts[i].position) for i in range(n)], np.float32)
        self.arc = np.array([pts[i].arc_length for i in range(n)], np.float32)
        self.half = np.array([pts[i].half_width for i in range(n)], np.float32)
        self.length = float(self.lib.TmnfRoute_GetReferenceLength(self.route))
        self.state = TmnfRaceState()

    def reset(self, rotation_rows, position):
        self.lib.TmnfRace_Reset(self.route, ctypes.byref(self.state), ctypes.byref(_iso(rotation_rows, position)))

    def step(self, rotation_rows, position):
        """One 10 ms tick. Call after the game has advanced the car (its post-tick transform)."""
        return self.lib.TmnfRace_Step(self.route, ctypes.byref(self.state), 0,
                                      ctypes.byref(_iso(rotation_rows, position)))

    def _sample(self, arc_length: np.float32, lower: int):
        if arc_length >= self.arc[-1]:
            return self.points[-1], self.half[-1]
        upper = len(self.arc) - 1
        while lower + 1 < upper:
            mid = lower + (upper - lower) // 2
            if self.arc[mid] <= arc_length:
                lower = mid
            else:
                upper = mid
        a, b = lower, lower + 1
        t = np.float32((arc_length - self.arc[a]) / (self.arc[b] - self.arc[a]))
        return self.points[a] + t * (self.points[b] - self.points[a]), self.half[a] + t * (self.half[b] - self.half[a])

    def centerline(self, rotation_rows, position) -> np.ndarray:
        """(8, 4): lookahead points in the car frame plus half width, as `write_rl_observation`."""
        R = np.asarray(rotation_rows, np.float32).reshape(3, 3)
        p = np.asarray(position, np.float32)
        out = np.zeros((8, 4), np.float32)
        for i, ahead in enumerate(LOOKAHEAD_M):
            point, half = self._sample(np.float32(self.state.arc_length + ahead), int(self.state.centerline_segment))
            out[i, :3] = R.T @ (point - p)
            out[i, 3] = half
        return out

    def close(self):
        if self.route:
            self.lib.TmnfRoute_Unload(self.route)
            self.route = None


def _np(value) -> np.ndarray:
    return np.asarray(value.to_numpy() if hasattr(value, "to_numpy") else value, np.float64)


def game_transform(game_state) -> tuple[np.ndarray, np.ndarray]:
    """(row-major rotation, position) of the car, as TMNF-C's `live_iso`."""
    dyna = game_state.dyna.current_state
    return _np(dyna.rotation).reshape(3, 3), _np(dyna.position)


def car_state_from_game(game_state, tracker: RouteTracker) -> CarState:
    """TMInterface `SimStateData` (after `tracker.step` on the same tick) -> CarState.

    Field mapping, checked against TMNF-C's `write_physics_observation` on a game capture
    (`tm_sim/analysis/live_obs_from_capture.py`): quaternion = dyna.current_state.quat in TMInterface's (x, y, z, w)
    order, identical to TMNF-C's; wheel speed = real_time_state.field_108 (TMNF-C `field6c`); damper =
    real_time_state.damper_absorb; contact / sliding = has_ground_contact / is_sliding; engine rpm =
    scene_mobil.engine.clamped_rpm (not actual_rpm); gear = scene_mobil.engine.gear.
    """
    dyna = game_state.dyna.current_state
    R, pos = game_transform(game_state)
    wheels = [game_state.simulation_wheels[i].real_time_state for i in range(4)]
    s = tracker.state
    return CarState(
        position=pos,
        rotation=_np(dyna.quat),
        linear_velocity=_np(dyna.linear_speed),
        angular_velocity=_np(dyna.angular_speed),
        wheel_speed=np.array([w.field_108 for w in wheels], np.float64),
        wheel_damper=np.array([w.damper_absorb for w in wheels], np.float64),
        wheel_contact=np.array([float(bool(w.has_ground_contact)) for w in wheels]),
        wheel_sliding=np.array([float(bool(w.is_sliding)) for w in wheels]),
        engine_rpm=float(game_state.scene_mobil.engine.clamped_rpm),
        gear=int(game_state.scene_mobil.engine.gear),
        lateral_offset=float(s.lateral_offset),
        track_half_width=float(s.half_width),
        progress=float(s.unwrapped_progress),
        centerline=tracker.centerline(R, pos).astype(np.float64),
        race_time_ms=int(game_state.race_time),
    )
