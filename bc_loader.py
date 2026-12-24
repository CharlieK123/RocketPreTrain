"""Rocket League BC loader for original 70-column v2 shards and IDM V2 labels.

Dependencies: Python 3.12, numpy>=1.26, zstandard>=0.22,
rocketsim==2.2.1, rlgym-rocket-league==2.0.1, and your PyTorch build.
Keep actions_279.csv alongside this file.

Stage matching raw .zst/.json/(optional .events.bin) and label
.idm.npz.zst/.idm.json files locally, in separate rank directories.
Prepare a rank directory once:
    python bc_loader.py data/gc/states --cache-dir data/gc/cache --workers 2

Then train, with the same cache reusable across epochs:
    items = [Shard.local("data/gc/states/shard_00000.zst",
                         "data/gc/cache", "data/gc/labels")]
    for batch in build_bc_loader(items, batch_size=512, epoch=0, device="cpu"):
        states, me, opp, pads = batch.inputs()
        velocity = states.player.velocity   # [B, 3]; states[i] also works
        wheel_contact = me.wheel_contact    # [B, 1]
        # batch.top1, batch.topk_ids, batch.soft_target_probs are targets.

Car orientation is corrected on load (see fix_orientation): the shards store it
with pitch and roll negated. Raw positions are uu, velocities are uu/s times 10, angular velocities
are rad/s times 1000, boosts are 0..255. The raw car jump/dodge counters
are NOT booleans. Use the reconstructed me/opp properties instead.
Each car has 13 mechanical features, including an experimental powerslide
slot (-1 unknown by default). Pads are 34 cooldown fractions (0 ready).
These are causal estimates, not exact simulator hidden state; replay timing,
contact, pad events, flip resets and collisions can introduce errors.
Targets use the original IDM V2 with the narrow rapid-dodge repair enabled
by default; set correct_labels=False for the unmodified labels. Never use
targets as observations. All observations are still raw/estimated, not the
final user-defined observation vectors. No downloads or network I/O occur.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import RocketSim as rs
import zstandard as zstd

# -------------------------------------------------------------------------
# Named raw state views
# -------------------------------------------------------------------------

def _xyz(*vectors):
    return tuple(f"{v}_{axis}" for v in vectors for axis in "xyz")


_PHYSICS = _xyz("pos", "vel", "ang_vel")
_CAR = (
    _PHYSICS
    + _xyz("fwd", "right", "up")
    + (
        "boost",
        "jump_active",
        "dodge_active",
        "double_jump_active",
        "boost_active",
        "ball_cam",
        "demolished",
        "respawn_timer",
    )
)
_ENV = (
    "seconds_remaining",
    "is_overtime",
    "ball_has_been_hit",
    "blue_score",
    "orange_score",
    "score_diff",
    "kickoff",
    "dt",
)
FEATURE_NAMES = tuple(
    f"{entity}.{field}"
    for entity, fields in (
        ("ball", _PHYSICS + ("hit_team_no",)),
        ("player", _CAR),
        ("opponent", _CAR),
        ("env", _ENV),
    )
    for field in fields
)


def _field(start, width=1):
    """Keep a trailing feature axis even for scalars, for cat(..., dim=-1)."""
    return property(lambda self: self.raw[..., start : start + width])


class _View:
    __slots__ = ("raw",)

    def __init__(self, raw):
        self.raw = raw


class Physics(_View):
    position = _field(0, 3)
    velocity = _field(3, 3)
    angular_velocity = _field(6, 3)


class Ball(Physics):
    hit_team_no = _field(9)


class Car(Physics):
    forward = _field(9, 3)
    right = _field(12, 3)
    up = _field(15, 3)
    boost = _field(18)
    jump_active = _field(19)
    dodge_active = _field(20)
    double_jump_active = _field(21)
    boost_active = _field(22)
    ball_cam = _field(23)
    demolished = _field(24)
    respawn_timer = _field(25)


class Environment(_View):
    seconds_remaining = _field(0)
    is_overtime = _field(1)
    ball_has_been_hit = _field(2)
    blue_score = _field(3)
    orange_score = _field(4)
    score_diff = _field(5)
    kickoff = _field(6)
    dt = _field(7)


def _column_order(names, width):
    names = tuple(names)
    if len(names) != width:
        raise ValueError(f"Got {width} columns and {len(names)} feature names")
    if names == FEATURE_NAMES:
        return None
    index = {name: i for i, name in enumerate(names)}
    if len(index) != len(names):
        raise ValueError("Duplicate feature names")
    missing = [name for name in FEATURE_NAMES if name not in index]
    if missing:
        raise ValueError(f"Missing raw replay fields: {missing}")
    return [index[name] for name in FEATURE_NAMES]


# v2-15hz shards store each car's (fwd, right, up) with pitch and roll negated:
# D R D with D = diag(1, 1, -1). Yaw, positions, velocities and angular velocities
# are correct. The stored basis is still right-handed, so determinant checks pass.
_ORIENTATION_SIGN = np.array([1, 1, -1, 1, 1, -1, -1, -1, 1], np.float32)


def fix_orientation(a):
    """Undo the exporter's pitch/roll flip, in place, on decoded float rows [..., 70].

    Apply exactly once, where raw rows are read from a v2-15hz shard.
    """
    for car in (10, 36):
        a[..., car + 9 : car + 18] *= _ORIENTATION_SIGN
    return a


class StateBatch(_View):
    """One frame or any leading dimensions, with features last.

    Without names, input must already follow FEATURE_NAMES. With names,
    selects and orders the 70 raw fields, ignoring extra columns. Indexing
    applies only to leading axes, e.g. states[i], states[:, -1], states[i, t].
    """

    def __init__(self, raw, feature_names: Sequence[str] = FEATURE_NAMES):
        if not hasattr(raw, "shape") or raw.ndim < 1:
            raise ValueError("Expected an array or tensor with a feature axis")
        order = _column_order(feature_names, raw.shape[-1])
        super().__init__(raw if order is None else raw[..., order])

    def __len__(self):
        if self.raw.ndim == 1:
            raise TypeError("A single frame has no batch axis")
        return len(self.raw)

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        return StateBatch(self.raw[key + (slice(None),)])

    @property
    def ball(self) -> Ball:
        return Ball(self.raw[..., :10])

    @property
    def player(self) -> Car:
        return Car(self.raw[..., 10:36])

    @property
    def opponent(self) -> Car:
        return Car(self.raw[..., 36:62])

    @property
    def env(self) -> Environment:
        return Environment(self.raw[..., 62:70])

    def to(self, device="cpu", **kwargs) -> StateBatch:
        """Convert the whole batch to a PyTorch tensor or move it once."""
        import torch

        return StateBatch(torch.as_tensor(self.raw).to(device=device, **kwargs))


def iter_batches(
    shard: str | Path,
    batch_size: int = 512,
    *,
    replay_index: int | None = None,
    device=None,
) -> Iterator[StateBatch]:
    """Stream a local .zst and its sibling .json in chronological order.

    Batches never cross a replay boundary. Short final batches are kept.
    replay_index is zero-based, so 1 selects game 2. Yields writable NumPy
    float32 by default. Set device="cpu" or "cuda" for PyTorch tensors.
    Requires numpy and zstandard. No Backblaze credentials needed.
    """
    import zstandard

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    path = Path(shard)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    rows, width = meta["shape"]
    dtype = np.dtype(meta["dtype"])
    if dtype.kind != "f":
        raise ValueError(f"Expected floating point states, got {dtype}")
    order = _column_order(meta["feature_names"], width)
    stride = width * dtype.itemsize
    replays = meta["replays"]
    if replay_index is not None:
        if not 0 <= replay_index < len(replays):
            raise IndexError("replay_index out of range")
        replays = [replays[replay_index]]

    with (
        path.open("rb") as src,
        zstandard.ZstdDecompressor().stream_reader(src) as reader,
    ):
        for replay in replays:
            start, length = replay["start"], replay["length"]
            if start < 0 or length < 0 or start + length > rows:
                raise ValueError("Invalid replay bounds in metadata")
            if reader.tell() != start * stride:
                reader.seek(start * stride)
            for offset in range(0, length, batch_size):
                n = min(batch_size, length - offset)
                buf = reader.read(n * stride)
                if len(buf) != n * stride:
                    raise EOFError(f"Truncated shard at row {start + offset}")
                raw = np.frombuffer(buf, dtype=dtype).reshape(n, width)
                if order is not None:
                    raw = raw[:, order]
                batch = StateBatch(fix_orientation(raw.astype(np.float32, order="C")))
                yield batch if device is None else batch.to(device)


# -------------------------------------------------------------------------
# Replay event parsing
# -------------------------------------------------------------------------

def load_events(path, meta):
    if not path.exists():
        return None
    info = meta["events"]
    if info["columns"] != ["time", "type", "arg"] or info["dtype"] != "float32":
        raise ValueError("Unknown event format")
    if any(
        info["types"][str(i)] != n
        for i, n in enumerate(
            ["handbrake_on", "handbrake_off", "boost_on", "boost_off"], 7
        )
    ):
        raise ValueError("Unexpected event codes")
    data = path.read_bytes()
    if data.startswith(b"\x28\xb5\x2f\xfd"):
        data = zstd.ZstdDecompressor().decompress(data)
    return np.frombuffer(data, "<f4").reshape(info["shape"])


def handbrakes(a, e):
    """Use only boost edges at or before the current frame for alignment.
    Unknown if no anchor, stale match, inconsistent boost or close to transition.
    Assumes event arg 0=self, 1=opponent, initial handbrake off.
    """
    out = np.full((len(a), 2), -1, np.float32)
    if len(e) == 0:
        return out
    clock = np.cumsum(a[:, 69], dtype=np.float64)
    boost = a[:, [32, 58]] > 0.5
    edges = np.argwhere(boost != np.vstack((np.zeros((1, 2), bool), boost[:-1])))
    stamps = {
        (k, v): np.sort(e[(e[:, 1] == 10 - v) & (e[:, 2] == k), 0])
        for k in range(2)
        for v in range(2)
    }
    # Anchor at first recorded boost-on near the start of the replay.
    wall = np.full(len(a), np.nan)
    slope = 1.04
    prev = None
    scores = a[:, 65] + a[:, 66]
    goals = np.sort(e[e[:, 1] == 2, 0])
    last_score = 0
    for i, k in edges:
        total = int(scores[i] - scores[0])
        if last_score < total <= len(goals):
            prev = i, float(goals[total - 1])
            # Estimate the offset from the observed score change.
            first = np.searchsorted(scores[: i + 1], scores[i])
            prev = first, prev[1]
            last_score = total
        v = int(boost[i, k])
        choices = stamps[k, v]
        if not len(choices):
            continue
        if prev is None:
            if not v or clock[i] > 12:
                continue
            t = float(choices[0])
        else:
            j, u = prev
            pred = u + slope * (clock[i] - clock[j])
            ix = np.searchsorted(choices, pred)
            t = min(choices[max(0, ix - 1) : ix + 1], key=lambda x: abs(x - pred))
            if abs(t - pred) > 0.30 or t < u - 0.03:
                continue
            if i - j > 12:
                slope = 0.85 * slope + 0.15 * np.clip(
                    (t - u) / (clock[i] - clock[j]), 0.96, 1.10
                )
        prev = i, float(t)
        stop = np.searchsorted(clock, clock[i] + 1.5)
        wall[i:stop] = t + slope * (clock[i:stop] - clock[i])
    valid = np.isfinite(wall)
    for k in range(2):
        for code in (9, 7):
            events = e[(e[:, 2] == k) & np.isin(e[:, 1], [code, code + 1])]
            if not len(events):
                valid[:] = False
                break
            t = events[:, 0]
            if np.any(np.diff(t) < 0):
                raise ValueError("Unsorted events")
            ix = np.searchsorted(t, wall + 1e-5)
            active = (ix > 0) & (events[ix - 1, 1] == code)
            if code == 9:
                valid &= active == boost[:, k]
            else:
                # Require a stable event state since the last reported switch.
                ok = valid & ((ix == 0) | (wall - t[ix - 1] > 0.04))
                out[ok, k] = active[ok]
    out[~valid] = -1
    return out


# -------------------------------------------------------------------------
# RocketSim-based causal reconstruction
# -------------------------------------------------------------------------

K = rs.RLConst
P = K.BoostPads
_BIG = {v.as_tuple() for v in P.LOCS_BIG_SOCCAR}
LOC = sorted(
    [*_BIG, *(v.as_tuple() for v in P.LOCS_SMALL_SOCCAR)], key=lambda p: (p[1], p[0])
)
PAD_XY = np.array(LOC, np.float32)[:, :2]
IS_BIG = np.array([p in _BIG for p in LOC])
COOLDOWN = np.where(IS_BIG, P.COOLDOWN_BIG, P.COOLDOWN_SMALL)
RADIUS = np.where(IS_BIG, P.CYL_RAD_BIG, P.CYL_RAD_SMALL)
FIELDS = (
    "wheel_contact",
    "has_flip",
    "flip_window_remaining",
    "untimed_flip",
    "jump_active",
    "jump_elapsed",
    "dodge_active",
    "dodge_elapsed",
    "dodge_forward",
    "dodge_right",
    "double_jump_active",
    "boost_active",
    "powerslide_active",
)


def init_sim(meshes=None):
    path = meshes or os.environ.get("RS_COLLISION_MESHES")
    if not path:
        try:
            spec = find_spec("rlgym.rocket_league")
            path = (
                Path(next(iter(spec.submodule_search_locations)))
                / "sim/collision_meshes"
            )
        except (ImportError, AttributeError, StopIteration, TypeError):
            path = "collision_meshes"
    if not list((Path(path) / "soccar").glob("*.cmf")):
        raise FileNotFoundError(
            "Supply --meshes parent directory containing soccar/*.cmf"
        )
    try:
        rs.init(str(path))
    except RuntimeError as exc:
        if "Already inited" not in str(exc):
            raise


class ContactProbe:
    """One isolated car and the recorded ball. No rollout of earlier errors."""

    def __init__(self, template):
        self.arena = rs.Arena()
        self.car = self.arena.add_car(rs.Team.BLUE, template)

    def __call__(self, car, ball):
        s = rs.CarState()
        s.is_on_ground = False
        s.pos = rs.Vec(*car[:3])
        s.rot_mat = rs.RotMat(*car[9:18])
        s.vel = rs.Vec(*(car[3:6] * 0.1))
        s.ang_vel = rs.Vec(*(car[6:9] * 0.001))
        self.car.set_state(s)
        b = rs.BallState()
        b.pos = rs.Vec(*ball[:3])
        b.vel = rs.Vec(*(ball[3:6] * 0.1))
        self.arena.ball.set_state(b)
        self.arena.step(1)
        return self.car.get_state().is_on_ground


def boundaries(a):
    # Ball teleport to centre, including post-goal transitions where kickoff
    # flag lags. Ordinary centre crossings must not reset pad timers.
    centre = (np.linalg.norm(a[:, :2], axis=1) < 2) & (abs(a[:, 2] - 93) < 15)
    reset = np.zeros(len(a), bool)
    reset[0] = True
    reset[1:] = (
        centre[1:]
        & ~centre[:-1]
        & (
            (np.abs(a[:-1, 1]) > 4000)
            | ((a[1:, 68] > 0.5) & (a[:-1, 68] < 0.5))
            | ((a[1:, 64] < 0.5) & (a[:-1, 64] > 0.5))
        )
    )
    return reset


def usable(c):
    return (
        (c[:, 24] < 0.5)
        & np.any(c[:, :3] != 0, axis=1)
        & (np.linalg.norm(c[:, 15:18], axis=1) > 0.9)
    )


def directions(c, i, heading):
    # Estimate horizontal impulse along the heading frozen at dodge onset.
    # Ignore weak evidence and retain zero for stalls/ambiguous motion.
    dv = (c[i, 3:5] - c[i - 1, 3:5]) * 0.1
    power = np.linalg.norm(dv)
    if power < 180 or power > 1400 or np.linalg.norm(heading) < 0.1:
        return 0.0, np.zeros(2)
    x, y = heading / np.linalg.norm(heading)
    d = np.array([x * dv[0] + y * dv[1], x * dv[1] - y * dv[0]])
    speed = min(1.0, abs(c[i - 1, 3] * x + c[i - 1, 4] * y) * 0.1 / K.CAR_MAX_SPEED)
    d[1] /= 1 + speed * (K.FLIP_SIDE_IMPULSE_MAX_SPEED_SCALE - 1)
    if d[0] < 0:
        d[0] /= K.FLIP_BACKWARD_IMPULSE_SCALE_X
    return power, d / np.linalg.norm(d)


def car_features(c, ball, times, reset, probe, handbrake=None):
    n = len(c)
    out = np.zeros((n, len(FIELDS)), np.float32)
    good = usable(c)
    counters = np.rint(c[:, 19:22]).astype(np.int32)
    active = counters & 1
    delta = np.diff(counters, axis=0, prepend=counters[:1])
    # A transition by two may contain a press and release between samples.
    onset = (delta > 0) & ((active == 1) | (delta >= 2))
    valid = False
    for i, t in enumerate(times):
        if not good[i]:
            valid = False
            continue
        fresh = reset[i] or not valid
        if fresh:
            jump = dodge = double = -np.inf
            deadline = -np.inf
            spent = untimed = landed = False
            direction = np.zeros(2)
            best = 0.0
            valid = True
        ground = probe(c[i], ball[i])
        j, d, h = onset[i] if not fresh else (False, False, False)
        if j:
            jump = t
            spent = untimed = False
            deadline = t + K.DOUBLEJUMP_MAX_DELAY
        jumping = bool(active[i, 0] and t - jump < K.JUMP_MAX_TIME)
        if jumping:
            deadline = t + K.DOUBLEJUMP_MAX_DELAY
        if d:
            dodge = t
            heading = c[i - 1, 9:11]
            direction = np.zeros(2)
            best = 0.0
        if h:
            double = t
        if d or h:
            spent, untimed = True, False
        # Recorded event counters can lead physics by one or two frames.
        # Do not immediately "land" on the pose from before takeoff.
        if j or d or h or jumping or t - max(jump, dodge, double) < 0.10:
            ground = False
        if ground:
            spent = untimed = False
            deadline = -np.inf
        elif landed and not (j or d or h or jumping or spent):
            untimed = True
        landed = ground
        flipping = bool(active[i, 1] and t - dodge < K.FLIP_TORQUE_TIME)
        if flipping and t - dodge <= 0.16 and i > 0:
            score, vec = directions(c, i, heading)
            if score > best:
                direction, best = vec, score
        timed = max(0.0, (deadline - t) / K.DOUBLEJUMP_MAX_DELAY)
        available = not (ground or spent) and (untimed or timed > 0)
        out[i] = (
            ground,
            available,
            timed if available and not untimed else 0,
            untimed and available,
            jumping,
            (t - jump) / K.JUMP_MAX_TIME if jumping else 0,
            flipping,
            (t - dodge) / K.FLIP_TORQUE_TIME if flipping else 0,
            direction[0] if flipping else 0,
            direction[1] if flipping else 0,
            active[i, 2],
            c[i, 22],
            -1 if handbrake is None else handbrake[i],
        )
    return out


def pad_features(cars, times, reset, pickup_times=None):
    """Canonical [frame,34], 0 ready. Optional verified (seconds,pad_index) rows."""
    n = len(times)
    last = np.full((n, 34), -np.inf)
    if pickup_times is not None:
        for t, p in pickup_times:
            i = np.searchsorted(times, t)
            if (
                i < n
                and t >= times[0]
                and t >= times[np.flatnonzero(reset[: i + 1])[-1]]
            ):
                last[i, int(p)] = max(last[i, int(p)], t)
    else:
        # Only grant a pickup with observed boost gain. Search backward
        # across the last 200ms to allow for delayed boost replication.
        for c in cars:
            valid = usable(c)
            gain = np.diff(c[:, 18], prepend=c[0, 18]) * (100 / 255)
            for i in np.flatnonzero((gain > 1) & valid & ~reset):
                best = np.inf
                chosen = None
                for j in range(i, max(0, i - 5), -1):
                    if times[i] - times[j] > 0.20 or reset[j] or not valid[j - 1]:
                        break
                    a, b = c[j - 1, :3], c[j, :3]
                    v = b - a
                    if np.linalg.norm(v) > max(
                        450, 2600 * (times[j] - times[j - 1]) + 100
                    ):
                        break
                    u = np.clip(
                        ((PAD_XY - a[:2]) @ v[:2]) / max(1, v[:2] @ v[:2]), 0, 1
                    )
                    dist = np.linalg.norm(PAD_XY - a[:2] - u[:, None] * v[:2], axis=1)
                    score = dist / (RADIUS + 30) + (times[i] - times[j]) * 2
                    score[
                        (a[2] + u * v[2] > 170)
                        | (dist > RADIUS + 30)
                        | ((gain[i] > 14) & ~IS_BIG)
                    ] = np.inf
                    p = np.argmin(score)
                    if score[p] < best:
                        best, chosen = score[p], p
                if chosen is not None:
                    last[i, chosen] = times[i]
    out = np.zeros_like(last, dtype=np.float32)
    for block in np.split(np.arange(n), np.flatnonzero(reset)[1:]):
        for p in np.flatnonzero(np.isfinite(last[block]).any(0)):
            ready = -np.inf
            for i in block[np.isfinite(last[block, p])]:
                start = last[i, p]
                if start < ready - 1e-5:
                    continue
                ready = start + COOLDOWN[p]
                stop = min(block[-1] + 1, np.searchsorted(times, ready))
                out[i:stop, p] = (ready - times[i:stop]) / COOLDOWN[p]
    return out


class Reconstructor:
    def __init__(self, meshes=None, body_templates=None):
        init_sim(meshes)
        self.templates = {23: "OCTANE", 4284: "OCTANE", 403: "DOMINUS"}
        self.templates.update(body_templates or {})
        self.probes = {}

    def __call__(self, raw, bodies=(23, 23), *, handbrake=None, pickups=None):
        """raw: decoded rows with fix_orientation already applied."""
        a = np.asarray(raw, np.float32)
        if a.ndim != 2 or a.shape[1] != 70 or not len(a) or not np.isfinite(a).all():
            raise ValueError("Expected a finite nonempty [T,70] replay")
        if np.any(a[:, 69] < 0):
            raise ValueError("Negative dt")
        times = np.cumsum(a[:, 69], dtype=np.float64)
        times -= times[0]
        reset = boundaries(a)
        cars = (a[:, 10:36], a[:, 36:62])
        features = []
        for k, c in enumerate(cars):
            template = self.templates.get(bodies[k], "OCTANE")
            if template not in self.probes:
                self.probes[template] = ContactProbe(getattr(rs.CarConfig, template))
            features.append(
                car_features(
                    c,
                    a[:, :9],
                    times,
                    reset,
                    self.probes[template],
                    None if handbrake is None else handbrake[:, k],
                )
            )
        pads = pad_features(cars, times, reset, pickups)
        return (*features, pads)


# -------------------------------------------------------------------------
# IDM V2 rapid jump-to-dodge target correction
# -------------------------------------------------------------------------

TABLE_HASH = "e3cd0f5c5045201232a3625f394508540ee53800ec2c1acf271e86eea2bfd495"


def load_action_table(path=None, expected_hash=TABLE_HASH):
    path = Path(path) if path else Path(__file__).with_name("actions_279.csv")
    table = np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(2, 10), dtype="<f4")
    if table.shape != (279, 8) or hashlib.sha256(table.tobytes()).hexdigest() != expected_hash:
        raise ValueError("Action table does not match IDM checkpoint")
    return table


def jump_mapping(table):
    # Same metric as the audited intervention. Preserve boost and handbrake
    # preferentially; the rest of the controls use nearest available action.
    distance = ((table[:, None] - table[None, :]) ** 2 *
                np.array([1, 1, 1, 1, 1, 0, 9, 4])).sum(-1)
    maps = []
    for bit in (0, 1):
        d = distance.copy()
        d[:, table[:, 5] != bit] = np.inf
        if not np.isfinite(d).any(axis=1).all():
            raise ValueError("No legal action for required jump bit")
        maps.append(d.argmin(1))
    return np.asarray(maps)


def events(c, t, live, typ):
    """Replicate the audited counter-onset and impulse evidence filters."""
    v = np.rint(c[:, 19 if typ == "jump" else 20]).astype(int)
    i = np.flatnonzero((np.diff(v) > 0) & (v[1:] % 2 == 1) & (v[:-1] % 2 == 0)) + 1
    i = i[(i >= 7) & (i + 6 < len(c))]
    ok = live & (c[:, 24] == 0) & np.any(c[:, :3] != 0, axis=1)
    ok &= np.r_[False, (np.diff(t) > 0) & (np.diff(t) <= .15)]
    ok &= np.r_[False, np.linalg.norm(np.diff(c[:, :3], axis=0), axis=1) < 500]
    i = i[ok[i[:, None] + np.arange(-3, 4)].all(1)]
    dv = np.diff(c[:, 3:6], axis=0, prepend=c[:1, 3:6]) / 10
    offsets = np.arange(-2, 4)
    if typ == "jump":
        i = i[(c[i-1, 2] < 30) & (c[i-1, 17] > .97) & (abs(c[i-1, 5]) < 600)]
        strength = dv[i[:, None] + offsets, 2]
        cutoff = 180
    else:
        strength = np.linalg.norm(dv[i[:, None] + offsets, :2], axis=2)
        cutoff = 250
    return i[strength.max(1) > cutoff]


def plan_corrections(a, replays, valid, trainable=None):
    """Return [N,2] int8 jump constraints (-1 unchanged, 0 release, 1 press).
    Future evidence is used exclusively to repair labels, never as input.
    """
    force = np.full((len(a), 2), -1, dtype=np.int8)
    for replay in replays:
        start, n = replay["start"], replay["length"]
        sl = slice(start, start + n)
        b = a[sl].astype("f")
        t = np.cumsum(b[:, 69], dtype=float)
        dead = np.maximum.accumulate(np.where(
            np.r_[False, np.diff(b[:, 65] + b[:, 66]) > 0], np.arange(n), -1))
        ready = np.maximum.accumulate(np.where(b[:, 64] < .5, np.arange(n), -1))
        active = dead <= ready
        for k, col in enumerate((10, 36)):
            c = b[:, col:col+26]
            ok = valid[sl] & active & (c[:, 24] == 0) & np.any(c[:, :3] != 0, axis=1)
            jumps = events(c, t, active, "jump")
            dodges = events(c, t, active, "dodge")
            # Adjacent counter rises imply two physical button presses without
            # a sampled release. Move first press one action row earlier,
            # release on its original action row, leave dodge action untouched.
            for d in dodges[np.isin(dodges - 1, jumps)]:
                j = d - 1
                if not ok[j-3:d+2].all():
                    continue
                if trainable is not None and not trainable[start+j-2:start+d, k].all():
                    continue
                if (force[start+j-2:start+j, k] != -1).any():
                    continue
                force[start+j-2:start+j, k] = (1, 0)
    return force


def remap_targets(top1, ids, probs, force, mapping):
    """Map hard and sparse soft labels through the same jump constraint.

    Merge duplicate bins and retain original probability mass. Hard labels
    retain the audited mapped top1 even if merging changes the soft mode.
    Zero-weight padding uses an in-range action ID.
    """
    corrected = force >= 0
    if not corrected.any():
        return top1, ids, probs
    top1, ids, probs = top1.copy(), ids.copy(), probs.copy()
    for r in np.flatnonzero(corrected):
        m = mapping[force[r]]
        top1[r] = m[top1[r]]
        mapped = m[ids[r]]
        unique, inverse = np.unique(mapped, return_inverse=True)
        combined = np.zeros(len(unique), dtype=np.float32)
        np.add.at(combined, inverse, probs[r])
        order = np.argsort(-combined, kind="stable")
        ids[r] = 0
        probs[r] = 0
        ids[r, :len(unique)] = unique[order]
        probs[r, :len(unique)] = combined[order]
    return top1, ids, probs


# -------------------------------------------------------------------------
# Shard cache and training batches
# -------------------------------------------------------------------------

VERSION = 2  # 2: car orientation fixed before contact reconstruction


def read_meta(path):
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    if (
        tuple(meta["feature_names"]) != FEATURE_NAMES
        or meta["shape"][1] != 70
        or meta["dtype"] != "float16"
    ):
        raise ValueError("Expected original v2 float16 70-column states")
    offset = 0
    for r in meta["replays"]:
        if r["start"] != offset or r["length"] < 1 or r["self_team"] != "blue":
            raise ValueError("Expected contiguous, blue-canonical replays")
        offset += r["length"]
    if offset != meta["shape"][0]:
        raise ValueError("Manifest row count mismatch")
    return meta


def fingerprint(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def decompress(path):
    with open(path, "rb") as src, zstd.ZstdDecompressor().stream_reader(src) as reader:
        return reader.read()


def valid_rows(a, gap=0.25):
    # t is the input. Never shift labels or use t+1 to construct features.
    ok = np.zeros(len(a), bool)
    ok[:-1] = (a[1:, 69] > 0) & (a[1:, 69] <= gap) & ~boundaries(a)[1:]
    # Drop post-goal frames until play resumes, preserving first kickoff decisions.
    goal = np.r_[False, np.diff(a[:, 65] + a[:, 66]) > 0]
    stopped = np.maximum.accumulate(np.where(goal, np.arange(len(a)), -1))
    ready = np.maximum.accumulate(np.where(a[:, 64] < 0.5, np.arange(len(a)), -1))
    ok &= stopped <= ready
    return ok


def prepare(shard, cache, *, meshes=None, body_templates=None, use_events=True):
    """Write one compact auxiliary file without modifying any source file."""
    shard = Path(shard)
    cache = Path(cache)
    meta = read_meta(shard)
    n = meta["shape"][0]
    rec = Reconstructor(meshes, body_templates)
    side = shard.with_suffix(".events.bin")
    events = load_events(side, meta) if use_events else None
    aux = np.empty((n, 60), np.float16)
    valid = np.zeros(n, bool)
    unknown = set()
    with shard.open("rb") as src, zstd.ZstdDecompressor().stream_reader(src) as reader:
        for r in meta["replays"]:
            start, length = r["start"], r["length"]
            sl = slice(start, start + length)
            a = fix_orientation(
                np.frombuffer(reader.read(length * 140), "<f2")
                .reshape(length, 70)
                .astype("f")
            )
            hb = None
            if events is not None:
                ix = r["ev_start"]
                e = events[ix : ix + r["ev_length"]]
                if len(e) != r["ev_length"]:
                    raise ValueError("Truncated event range")
                hb = handbrakes(a, e)
            bodies = r.get("car_bodies") or [None, None]
            unknown.update(str(b) for b in bodies if b not in rec.templates)
            m, o, p = rec(a, bodies, handbrake=hb)
            aux[sl] = np.column_stack((m, o, p))
            valid[sl] = valid_rows(a)
        if reader.read(1):
            raise ValueError("Unexpected bytes after final replay")
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.name + f".{os.getpid()}.tmp")
    if cache.resolve() in (
        shard.resolve(),
        side.resolve(),
        shard.with_suffix(".json").resolve(),
    ):
        raise ValueError("Choose a separate cache file")
    try:
        with tmp.open("wb") as f:
            np.savez_compressed(
                f,
                aux=aux,
                valid=valid,
                version=VERSION,
                manifest_hash=fingerprint(shard.with_suffix(".json")),
                raw_hash=fingerprint(shard),
                event_hash=fingerprint(side) if events is not None else "",
                unknown_bodies=sorted(unknown),
            )
        tmp.replace(cache)
    finally:
        tmp.unlink(missing_ok=True)
    return {
        "rows": n,
        "replays": len(meta["replays"]),
        "valid": int(valid.sum()),
        "unknown_bodies": sorted(unknown),
        "events": events is not None,
        "handbrake_unknown": float((aux[:, [12, 25]] < 0).mean()),
    }


@dataclass(frozen=True)
class Shard:
    states: Path
    cache: Path
    labels: Path | None = None
    label_meta: Path | None = None

    @classmethod
    def local(cls, states, cache_dir, label_dir=None):
        s = Path(states)
        stem = s.stem
        return cls(
            s,
            Path(cache_dir) / (stem + f".aux-v{VERSION}.npz"),  # keeps older caches
            Path(label_dir) / (stem + ".idm.npz.zst") if label_dir else None,
        )


def read_targets(
    path, n, *, manifest=None, source=None, replays=None, table_hash=TABLE_HASH
):
    path = Path(path)
    meta_path = (
        Path(manifest) if manifest else path.with_suffix("").with_suffix(".json")
    )
    m = json.loads(meta_path.read_text())
    if (
        m["rows"] != n
        or m["top_k"] != 16
        or m["invalid_action_sentinel"] != 65535
        or m["perspectives"] != ["player", "opponent"]
        or m["checkpoint"]["table_sha256"] != table_hash
        or (replays is not None and m["replays"] != replays)
        or (
            source
            and not (
                source == m["source_shard"] or source.endswith("_" + m["source_shard"])
            )
        )
    ):
        raise ValueError("IDM source/rows/perspective/table mismatch")
    spec = {
        "top1": ((n, 2), "uint16"),
        "conf": ((n, 2), "float16"),
        "valid": ((n,), "bool"),
        "topk_ids": ((n, 2, 16), "uint16"),
        "topk_probs": ((n, 2, 16), "float16"),
    }
    with np.load(io.BytesIO(decompress(path)), allow_pickle=False) as z:
        y = {k: z[k] for k in spec}
    for k, (shape, dtype) in spec.items():
        if y[k].shape != shape or y[k].dtype != np.dtype(dtype):
            raise ValueError(f"Bad label shape or dtype for {k}")
    if y["valid"].sum() != m["valid_rows"]:
        raise ValueError("IDM valid count mismatch")
    for i in range(0, n, 32768):
        sl = slice(i, i + 32768)
        mask = y["valid"][sl]
        ids = y["topk_ids"][sl][mask]
        prob = y["topk_probs"][sl][mask].astype("f")
        if (
            np.any(ids >= 279)
            or not np.isfinite(prob).all()
            or np.any(prob < 0)
            or np.any(np.diff(prob, axis=-1) > 0)
            or np.any(prob.sum(-1) > 1.002)
            or np.any(prob[..., 0] <= 0)
            or np.any(ids[..., 0] != y["top1"][sl][mask])
            or np.any(prob[..., 0] != y["conf"][sl][mask])
        ):
            raise ValueError("Invalid top-k targets on retained rows")
    return y


class Mechanics:
    def __init__(self, raw):
        self.raw = raw

    def __getattr__(self, key):
        if key == "dodge_direction":
            return self.raw[..., 8:10]
        if key in FIELDS:
            i = FIELDS.index(key)
            return self.raw[..., i : i + 1]
        raise AttributeError(key)


@dataclass
class Batch:
    states: StateBatch
    player: Mechanics
    opponent: Mechanics
    pad_recharge: object
    row: object
    perspective: object
    top1: object = None
    confidence: object = None
    topk_ids: object = None
    topk_probs: object = None

    original_top1: object = None
    label_corrected: object = None

    @property
    def soft_target_probs(self):
        """Conditional top-k distribution; original retained mass stays in topk_probs."""
        if self.topk_probs is None:
            return None
        return self.topk_probs / self.topk_probs.sum(-1)[..., None]

    def inputs(self):
        """Both car feature blocks are [B,13], plus [B,34] pad fractions."""
        return self.states, self.player, self.opponent, self.pad_recharge


def make_batch(a, aux, y, rows, view, device, force=None, mapping=None):
    raw = fix_orientation(a[rows].astype("f"))
    features = aux[rows].astype("f")
    mirror = view == 1
    if mirror.any():
        x = raw[mirror]
        x[:, 10:62] = np.concatenate((x[:, 36:62], x[:, 10:36]), axis=1)
        for start, num in ((0, 3), (10, 6), (36, 6)):
            x[:, start : start + 3 * num].reshape(-1, num, 3)[:, :, :2] *= -1
        x[:, [65, 66]] = x[:, [66, 65]]
        x[:, 67] *= -1
        x[:, 9] = np.where(np.isin(x[:, 9], [0, 1]), 1 - x[:, 9], x[:, 9])
        raw[mirror] = x
        features[mirror, :26] = (
            features[mirror, :26].reshape(-1, 2, 13)[:, ::-1].reshape(-1, 26)
        )
        features[mirror, 26:] = features[mirror, 26:][:, ::-1]
    # Invalid opponent locations must not look like a live car at midfield.
    demo = raw[:, 60] > 0.5
    raw[demo, 36:60] = 0

    def convert(x):
        if device is None:
            return x
        import torch

        return torch.from_numpy(x).to(device)

    raw, features = convert(raw), convert(features)
    targets = []
    if y is not None:
        original = y["top1"][rows, view].astype("int64")
        ids = y["topk_ids"][rows, view].astype("int64")
        probs = y["topk_probs"][rows, view].astype("f")
        bits = force[rows, view] if force is not None else np.full(len(rows), -1)
        hard, ids, probs = remap_targets(original, ids, probs, bits, mapping)
        # For repaired targets confidence means retained mass on the mapped
        # hard action, not a new calibrated IDM confidence.
        confidence = y["conf"][rows, view].astype("f")
        repaired = bits >= 0
        confidence[repaired] = (probs[repaired] * (ids[repaired] == hard[repaired, None])).sum(-1)
        targets = [convert(x) for x in
                   (hard, confidence, ids, probs, original, bits >= 0)]
    return Batch(
        StateBatch(raw),
        Mechanics(features[:, :13]),
        Mechanics(features[:, 13:26]),
        features[:, 26:],
        convert(rows),
        convert(view),
        *targets,
    )


def countdown_mask(a):
    # Keep the final stationary row before the first motion in each kickoff.
    # Used only to select BC rows, never to construct an observation.
    moving = (np.abs(a[:, 13:15]) > 100).any(1) | (np.abs(a[:, 39:41]) > 100).any(1)
    pre = a[:, 64] < 0.5
    keep = np.ones(len(a), bool)
    edges = np.flatnonzero(np.diff(np.r_[False, pre, False]))
    for start, stop in edges.reshape(-1, 2):
        ii = np.flatnonzero(moving[start:stop])
        first = start + ii[0] if ii.size else stop
        keep[start : max(start, first - 1)] = False
    return keep


def build_bc_loader(
    shards,
    batch_size=512,
    *,
    epoch=0,
    seed=67,
    shuffle=True,
    mirror=True,
    drop_countdown=True,
    use_handbrake=False,
    device="cpu",
    require_labels=True,
    verify=True,
    table_hash=TABLE_HASH,
    correct_labels=True,
    action_table=None,
):
    """One epoch, one local shard in memory at a time. Use device=None for NumPy."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    mapping = jump_mapping(load_action_table(action_table, table_hash)) if correct_labels else None
    rng = np.random.default_rng([seed, epoch])
    shards = list(shards)
    if not shards:
        raise ValueError("No shards supplied")
    if shuffle:
        rng.shuffle(shards)
    for item in shards:
        if require_labels and not item.labels:
            raise ValueError(
                "No IDM labels. Use require_labels=False only for inspection."
            )
        meta = read_meta(item.states)
        n = meta["shape"][0]
        with np.load(item.cache, allow_pickle=False) as z:
            if (
                z["version"] != VERSION
                or z["manifest_hash"]
                != fingerprint(Path(item.states).with_suffix(".json"))
                or (verify and z["raw_hash"] != fingerprint(item.states))
            ):
                raise ValueError("Stale cache, rebuild it")
            aux, ok = z["aux"], z["valid"]
        if aux.shape != (n, 60) or ok.shape != (n,):
            raise ValueError("Bad cache dimensions")
        a = np.frombuffer(decompress(item.states), "<f2").reshape(n, 70)
        if drop_countdown:
            ok &= countdown_mask(a)
        if not use_handbrake:
            aux[:, [12, 25]] = -1
        y = None
        if item.labels:
            y = read_targets(
                item.labels,
                n,
                manifest=item.label_meta,
                source=Path(item.states).name,
                replays=len(meta["replays"]),
                table_hash=table_hash,
            )
            ok &= y["valid"]
        # Pack the perspective into the low bit for shuffling.
        live = [usable(a[:, 10:36].astype("f")), usable(a[:, 36:62].astype("f"))]
        eligible = np.column_stack([ok & live[k] & (live[1-k] | (a[:, 60 - 26*k] > 0.5)) for k in range(2)])
        force = None
        if y is not None and correct_labels:
            force = plan_corrections(a, meta["replays"], y["valid"], trainable=eligible)
        pair = np.concatenate(
            [
                np.flatnonzero(eligible[:, k])
                * 2
                + k
                for k in range(2 if mirror else 1)
            ]
        )
        if shuffle:
            rng.shuffle(pair)
        for i in range(0, len(pair), batch_size):
            ids = pair[i : i + batch_size]
            yield make_batch(a, aux, y, ids // 2, ids % 2, device, force, mapping)
        del a, aux, y, pair, live, force, eligible


# -------------------------------------------------------------------------
# Single-shard or directory-wide cache preparation
# -------------------------------------------------------------------------

def _prepare_job(job):
    path, folder, meshes, force, use_events = job
    output = Shard.local(path, folder).cache
    if output.is_file() and not force:
        ev = path.with_suffix(".events.bin")
        with np.load(output, allow_pickle=False) as z:
            if (
                z["version"] == VERSION
                and z["raw_hash"] == fingerprint(path)
                and z["manifest_hash"] == fingerprint(path.with_suffix(".json"))
                and z["event_hash"] == (fingerprint(ev) if use_events and ev.exists() else "")
            ):
                return path.name, "already prepared"
    return path.name, prepare(path, output, meshes=meshes, use_events=use_events)


def prepare_many(source, cache_dir, *, workers=2, meshes=None, force=False, use_events=True):
    """Prepare all original local state shards in one directory, or one shard."""
    source, cache_dir = Path(source), Path(cache_dir)
    if workers <= 0:
        raise ValueError("workers must be positive")
    if source.is_dir():
        files = sorted(p for p in source.glob("*.zst") if not p.name.endswith(".idm.npz.zst"))
    elif source.is_file() and source.suffix == ".zst" and not source.name.endswith(".idm.npz.zst"):
        files = [source]
    else:
        files = []
    if not files:
        raise ValueError("No original state shards found")
    jobs = [(p, cache_dir, meshes, force, use_events) for p in files]
    if workers == 1:
        yield from map(_prepare_job, jobs)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(_prepare_job, jobs)


def main():
    parser = argparse.ArgumentParser(description="Prepare local Rocket League BC shard caches.")
    parser.add_argument("source", type=Path, help="One state .zst file or directory containing state shards")
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--meshes")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-events", action="store_true")
    args = parser.parse_args()
    for result in prepare_many(args.source, args.cache_dir, workers=args.workers,
                               meshes=args.meshes, force=args.force, use_events=not args.no_events):
        print(*result, flush=True)


if __name__ == "__main__":
    main()
